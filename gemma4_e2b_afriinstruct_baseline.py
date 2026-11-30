#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-only
# Adapted from Unsloth's Gemma 4 E2B Text notebook export:
# https://github.com/unslothai/notebooks/blob/main/python_scripts/Gemma4_%28E2B%29-Text.py
# Upstream export SHA-256: 70558b2dc59db227c451a6c600ab6dc9268c71c4dfd3eca6b411880c3812c011
"""Run the single-GPU BF16 LoRA AfriInstruct baseline with Unsloth."""

import argparse
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "unsloth_setup_files" / "afriinstruct_full_studio_4096"
SPLITS = {
    "train": (DATA_DIR / "studio_train_4096.parquet", 8_706_695),
    "validation": (DATA_DIR / "studio_validation_4096.parquet", 87_625),
}
MODEL = "google/gemma-4-E2B-it"
MODEL_REVISION = "9dbdf8a839e4e9e0eb56ed80cc8886661d3817cf"
MAX_LENGTH = 4096
SEED = 42
RANK = 16
TRAINABLE_PARAMS = 26_333_184
INSTRUCTION = "<|turn>user\n"
RESPONSE = "<|turn>model\n"
LORA_MODULES = {
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    "per_layer_input_gate", "per_layer_projection", "per_layer_model_projection",
}


def check_data():
    from pyarrow.parquet import ParquetFile

    for split, (path, expected_rows) in SPLITS.items():
        with ParquetFile(path) as parquet:
            if parquet.metadata.num_rows != expected_rows:
                raise ValueError(f"Unexpected {split} row count in {path}")
            first_batch = next(parquet.iter_batches(batch_size=16, columns=["messages"]))
            for row in first_batch.column("messages").to_pylist():
                if [turn["role"] for turn in row] != ["user", "assistant"]:
                    raise ValueError(f"Unexpected conversation schema in {path}")
        print(f"{split}: {expected_rows:,} rows in {path}", flush=True)


def encode_conversations(examples, tokenizer):
    texts = tokenizer.apply_chat_template(
        examples["messages"], tokenize=False, add_generation_prompt=False
    )
    # The Parquet length audit counted the rendered template without extra special tokens.
    input_ids = tokenizer(texts, add_special_tokens=False, return_attention_mask=False)["input_ids"]
    if any(len(ids) > MAX_LENGTH for ids in input_ids):
        raise ValueError("An AfriInstruct conversation exceeded the audited 4,096-token limit")
    # The composite Gemma trainer expects type IDs with its pretokenized input. Zero denotes text.
    return {"input_ids": input_ids, "token_type_ids": [[0] * len(ids) for ids in input_ids]}


def load_splits(smoke):
    from datasets import Dataset, DatasetDict, load_dataset
    from pyarrow.parquet import ParquetFile

    if not smoke:
        return load_dataset("parquet", data_files={split: str(path) for split, (path, _) in SPLITS.items()})

    splits = DatasetDict()
    for split, (path, _) in SPLITS.items():
        samples = []
        with ParquetFile(path) as parquet:
            groups = range(0, parquet.num_row_groups, max(1, parquet.num_row_groups // 16))
            batch_size = 256 if split == "train" else 12
            for group in groups:
                batch = next(parquet.iter_batches(batch_size=batch_size, row_groups=[group], columns=["messages"]))
                samples.extend(batch.column("messages").to_pylist())
        splits[split] = Dataset.from_dict({"messages": samples})
    return splits


def lora_targets(named_modules, linear_type, shared_from):
    targets = []
    for name, module in named_modules:
        leaf = name.rsplit(".", 1)[-1]
        if ".language_model." not in name or leaf not in LORA_MODULES:
            continue
        if not isinstance(module, linear_type):
            continue
        decoder_layer = re.search(r"\.layers\.(\d+)\.", name)
        if leaf in {"k_proj", "v_proj"} and decoder_layer:
            if int(decoder_layer.group(1)) >= shared_from:
                continue
        targets.append(name)
    return sorted(targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="Check local Parquet inputs without CUDA")
    modes.add_argument("--smoke", action="store_true", help="Run two optimizer steps on sampled rows")
    parser.add_argument("--output-dir", type=Path, help="Directory for checkpoints and final adapter")
    parser.add_argument("--resume-from-checkpoint", type=Path, help="Resume from a Trainer checkpoint")
    args = parser.parse_args()

    check_data()
    if args.check:
        return

    # Unsloth must patch Transformers and TRL before they are imported.
    from unsloth import FastModel
    from unsloth.chat_templates import get_chat_template, train_on_responses_only
    import torch
    from datasets import Features, Sequence, Value
    from transformers import set_seed
    from trl import SFTConfig, SFTTrainer

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expose one BF16-capable CUDA GPU, for example with CUDA_VISIBLE_DEVICES=0")
    run_name = "gemma4-e2b-afriinstruct-lora-" + ("smoke" if args.smoke else "full-1k")
    output_dir = args.output_dir or ROOT / "outputs" / run_name
    if args.resume_from_checkpoint:
        if not (args.resume_from_checkpoint / "trainer_state.json").is_file():
            parser.error("--resume-from-checkpoint must point to a Trainer checkpoint")
    elif output_dir.exists() and any(output_dir.iterdir()):
        parser.error(f"{output_dir} already contains a run. Use --output-dir or resume a checkpoint.")

    set_seed(SEED)
    model, processor = FastModel.from_pretrained(
        model_name=MODEL,
        revision=MODEL_REVISION,
        use_exact_model_name=True,
        max_seq_length=MAX_LENGTH,
        dtype=torch.bfloat16,
        load_in_4bit=False,
        load_in_16bit=True,
        full_finetuning=False,
        attn_implementation="sdpa",
        use_gradient_checkpointing=False,
        offload_embedding=False,
    )
    model.config.use_cache = False
    text_config = model.config.text_config
    text_config.use_cache = False
    shared_from = text_config.num_hidden_layers - text_config.num_kv_shared_layers
    targets = lora_targets(model.named_modules(), torch.nn.Linear, shared_from)
    if len(targets) != 276:
        raise RuntimeError(f"Expected 276 AfriInstruct LoRA targets, found {len(targets)}")
    model = FastModel.get_peft_model(
        model,
        target_modules="(?:" + "|".join(re.escape(name) for name in targets) + ")",
        finetune_vision_layers=False,
        finetune_audio_layers=False,
        finetune_language_layers=True,
        r=RANK,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        random_state=SEED,
        use_gradient_checkpointing=False,
    )
    # NeMo initializes LoRA A with Xavier normal and leaves B at zero.
    set_seed(SEED)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.requires_grad and ".lora_A." in name:
                torch.nn.init.xavier_normal_(param)
    actual_trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    if actual_trainable != TRAINABLE_PARAMS:
        raise RuntimeError(f"Expected {TRAINABLE_PARAMS:,} trainable parameters, found {actual_trainable:,}")

    tokenizer = get_chat_template(getattr(processor, "tokenizer", processor), chat_template="gemma-4")
    dataset = load_splits(args.smoke)
    for split, rows in dataset.items():
        dataset[split] = rows.map(
            encode_conversations,
            batched=True,
            fn_kwargs={"tokenizer": tokenizer},
            remove_columns=rows.column_names,
            features=Features({"input_ids": Sequence(Value("int32")), "token_type_ids": Sequence(Value("int8"))}),
            desc=f"Tokenizing {split} AfriInstruct conversations",
        )

    interval = 2 if args.smoke else 100
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        args=SFTConfig(
            output_dir=str(output_dir),
            max_length=MAX_LENGTH,
            packing=True,
            packing_strategy="bfd",
            eval_packing=False,
            bf16=True,
            gradient_checkpointing=False,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=8,
            max_steps=2 if args.smoke else 1000,
            warmup_steps=1 if args.smoke else 50,
            learning_rate=2e-4,
            lr_scheduler_type="cosine_with_min_lr",
            lr_scheduler_kwargs={"min_lr": 2e-5},
            optim="adamw_torch",
            adam_beta1=0.9,
            adam_beta2=0.95,
            adam_epsilon=1e-8,
            weight_decay=0.01,
            max_grad_norm=1.0,
            seed=SEED,
            data_seed=SEED,
            eval_strategy="steps",
            eval_steps=interval,
            save_strategy="steps",
            save_steps=interval,
            logging_steps=1 if args.smoke else 10,
            prediction_loss_only=True,
            include_num_input_tokens_seen="non_padding",
            report_to="none",
        ),
    )
    if not trainer.args.packing or "seq_lengths" not in trainer.train_dataset.column_names:
        raise RuntimeError("The runtime did not enable boundary-aware training packing")
    trainer = train_on_responses_only(trainer, instruction_part=INSTRUCTION, response_part=RESPONSE)
    for split in (trainer.train_dataset, trainer.eval_dataset):
        row = split[0]
        if not (any(label == -100 for label in row["labels"]) and any(label != -100 for label in row["labels"])):
            raise RuntimeError("Expected masked instruction tokens and supervised response tokens")

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "baseline.json").write_text(json.dumps({
        "model": MODEL,
        "revision": MODEL_REVISION,
        "data": {split: {"path": str(path), "rows": len(dataset[split])} for split, (path, _) in SPLITS.items()},
        "lora_targets": targets,
        "trainable_parameters": actual_trainable,
        "training_args": trainer.args.to_dict(),
    }, indent=2) + "\n")
    result = trainer.train(resume_from_checkpoint=str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None)
    trainer.save_metrics("train", result.metrics)
    trainer.save_state()
    adapter_dir = output_dir / "final_adapter"
    trainer.save_model(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))


if __name__ == "__main__":
    main()

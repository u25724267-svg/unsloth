"""Audit, train, or evaluate Gemma 4 12B Unified QLoRA on K6 P2."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random

MODEL = "unsloth/gemma-4-12b-it"
REVISION = "55cdba0740a9765956f49501f689a66b098feda3"
RECIPE = "2362e6c4e2024c494277fdf84a289c2e001eae53"
SEED = 3407
MAX_LENGTH = 4096
PILOT_STEPS = 24
ROWS = {"train": 153273, "validation": 23470}
TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
MANIFEST_HASHES = {
    "train_meta.json": "37f2abcb40d91700d2969cb962f99423eaba00e72519b7e1cc2ed2a57e516a02",
    "validation_meta.json": "09142fdc9c39b05bb05b3de680433db85e477a688bcf269b9224f3256bc40252",
    "summary.json": "ac39fc5d90a2f53869fb790334472b2f9ce36482a0a82dbce226afd6aad4331c",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "pilot", "full", "evaluate"))
    parser.add_argument("--model", type=Path, default=Path("/model"))
    parser.add_argument("--data", type=Path, default=Path("/data/mixture-p2-v2"))
    parser.add_argument("--output", type=Path, default=Path("/work"))
    parser.add_argument("--run-id")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    if args.mode != "audit" and not args.run_id:
        parser.error("--run-id is required for a GPU run")
    if args.resume and args.mode != "full":
        parser.error("--resume requires full mode")
    if bool(args.adapter) != (args.mode == "evaluate"):
        parser.error("--adapter is required only in evaluate mode")
    return args


def records(root, split):
    manifest = json.loads((root / f"{split}_meta.json").read_text())
    for entry in manifest.values():
        path = root / entry["file_name"]
        with path.open(encoding="utf-8") as shard:
            for line in shard:
                row = json.loads(line)
                yield {key: row[key] for key in ("messages", "lang", "task", "_text_tokens")}


def check_manifests(root):
    for name, expected in MANIFEST_HASHES.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"K6 manifest differs from the completed runs: {root / name}")


def select_rows(dataset, per_cell, include_longest=False):
    rng = random.Random(SEED)
    cells = defaultdict(list)
    for index, (lang, task) in enumerate(zip(dataset["lang"], dataset["task"], strict=True)):
        cells[lang, task].append(index)
    lengths = list(dataset["_text_tokens"]) if include_longest else None
    selected = []
    for indices in cells.values():
        if lengths is not None:
            longest = max(indices, key=lengths.__getitem__)
            selected.append(longest)
            indices = [index for index in indices if index != longest]
        quota = per_cell - int(include_longest)
        selected.extend(rng.sample(indices, min(quota, len(indices))))
    return dataset.select(sorted(selected))


def encoder(tokenizer):
    from unsloth.chat_templates import train_on_responses_only

    masker = train_on_responses_only(
        None, tokenizer=tokenizer, return_function=True,
        instruction_part="<|turn>user\n", response_part="<|turn>model\n",
    )

    def encode(batch):
        texts = tokenizer.apply_chat_template(
            batch["messages"], tokenize=False, add_generation_prompt=False,
        )
        ids = tokenizer(texts, add_special_tokens=False, return_attention_mask=False)["input_ids"]
        labels = [[int(token) for token in row] for row in masker({"input_ids": ids})["labels"]]
        for sequence, label in zip(ids, labels, strict=True):
            if len(sequence) != len(label):
                raise ValueError("Assistant mask length differs from the input length")
            if not label or label[0] != -100 or all(token == -100 for token in label):
                raise ValueError("Expected masked prompts and a nonempty assistant response")
        return {"input_ids": ids, "labels": labels}

    return encode


def audit(args):
    from itertools import batched

    from unsloth import get_chat_template
    from transformers import AutoTokenizer

    tokenizer = get_chat_template(
        AutoTokenizer.from_pretrained(args.model, local_files_only=True), chat_template="gemma-4"
    )
    encode = encoder(tokenizer)
    report = {}
    for split, expected in ROWS.items():
        count = longest = overlength = input_tokens = assistant_tokens = 0
        for batch in batched(records(args.data, split), 128):
            encoded = encode({"messages": [row["messages"] for row in batch]})
            lengths = [len(ids) for ids in encoded["input_ids"]]
            count += len(batch)
            longest = max(longest, *lengths)
            overlength += sum(length > MAX_LENGTH for length in lengths)
            input_tokens += sum(lengths)
            assistant_tokens += sum(sum(token != -100 for token in labels) for labels in encoded["labels"])
        result = dict(records=count, input_tokens=input_tokens, assistant_tokens=assistant_tokens,
                      max_length=longest, overlength=overlength)
        report[split] = result
        if count != expected or overlength:
            raise ValueError(f"{split}: expected {expected} records within {MAX_LENGTH} tokens, got {result}")
        print(split, json.dumps(result), flush=True)
    return report


def load_model(path):
    from unsloth import FastModel, get_chat_template
    from bitsandbytes.nn import Linear4bit
    import torch
    from transformers import BitsAndBytesConfig, set_seed

    set_seed(SEED)
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This recipe needs one BF16-capable CUDA device")
    model, processor = FastModel.from_pretrained(
        model_name=str(path), use_exact_model_name=True, local_files_only=True,
        max_seq_length=MAX_LENGTH, dtype=torch.bfloat16, load_in_4bit=True,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        full_finetuning=False, use_gradient_checkpointing="unsloth", fast_inference=False,
    )
    quantized = [
        module for name, module in model.named_modules()
        if ".language_model." in name and isinstance(module, Linear4bit)
    ]
    if not getattr(model, "is_loaded_in_4bit", False) or not quantized:
        raise RuntimeError("The language model did not load with bitsandbytes 4-bit layers")
    for layer in quantized:
        state = layer.weight.quant_state
        if state is None or state.quant_type != "nf4" or not state.nested or layer.compute_dtype != torch.bfloat16:
            raise RuntimeError("The loaded language weights do not use double-quantized NF4 with BF16 compute")
    model = FastModel.get_peft_model(
        model, target_modules=sorted(TARGETS),
        finetune_vision_layers=False, finetune_audio_layers=False, finetune_language_layers=True,
        finetune_attention_modules=True, finetune_mlp_modules=True,
        r=8, lora_alpha=8, lora_dropout=0, bias="none", random_state=SEED,
        use_gradient_checkpointing="unsloth", use_rslora=False,
    )
    adapter_config = model.peft_config["default"]
    adapter_config.base_model_name_or_path = MODEL
    adapter_config.revision = REVISION
    trainable = {name: value.numel() for name, value in model.named_parameters() if value.requires_grad}
    if not trainable or any(".language_model." not in name or ".lora_" not in name for name in trainable):
        raise RuntimeError("Expected only language attention and MLP LoRA parameters to be trainable")
    tokenizer = get_chat_template(getattr(processor, "tokenizer", processor), chat_template="gemma-4")
    return model, processor, tokenizer, len(quantized), trainable


def tracker(output, run_id, mode, resume):
    from dotenv import dotenv_values
    import wandb

    config = dotenv_values("/run/secrets/experiment.env", interpolate=False)
    if (config.get("WANDB_ENTITY"), config.get("WANDB_PROJECT")) != ("dsfsi", "unsloth-sft-runs"):
        raise RuntimeError("Expected W&B destination dsfsi/unsloth-sft-runs")
    if not config.get("WANDB_API_KEY") or config.get("WANDB_MODE") != "online":
        raise RuntimeError("Online W&B logging is required")
    os.environ.update(
        WANDB_API_KEY=config["WANDB_API_KEY"], WANDB_MODE="online", WANDB_DIR="/logs/wandb",
        WANDB_LOG_MODEL="false", WANDB_WATCH="false", WANDB_DISABLE_CODE="true",
    )
    id_file = output / "wandb-id.txt"
    run = wandb.init(
        entity="dsfsi", project="unsloth-sft-runs",
        group="gemma4-12b-k6-p2-nf4-r8", name=run_id, job_type=mode,
        id=id_file.read_text().strip() if resume else None, resume="must" if resume else None,
        tags=["gemma4-12b", "kseries", "k6", "p2", "qlora", "slurm" if os.getenv("SLURM_JOB_ID") else "standalone"],
        config={"model": MODEL, "model_revision": REVISION, "recipe_commit": RECIPE, "seed": SEED},
    )
    id_file.write_text(run.id + "\n")
    (output / "wandb-url.txt").write_text(run.url + "\n")
    return run


def check_packing(trainer, pilot):
    if not trainer.args.packing or "seq_lengths" not in trainer.train_dataset.column_names:
        raise RuntimeError("Trainer refused packing or omitted document boundaries")
    if pilot and len(trainer.train_dataset) < PILOT_STEPS * 4:
        raise RuntimeError("Pilot sample cannot support the requested number of optimizer updates")
    sample = next(row for row in trainer.train_dataset if len(row["seq_lengths"]) > 1)
    offset = 0
    for length in sample["seq_lengths"]:
        label = sample["labels"][offset:offset + length]
        if len(label) != length or label[0] != -100 or all(token == -100 for token in label):
            raise RuntimeError("Invalid assistant labels at a packed document boundary")
        offset += length
    if offset != len(sample["input_ids"]):
        raise RuntimeError("Packed row lengths do not cover its input tokens")


def check_encoding(encode):
    def checked(batch):
        result = encode(batch)
        if any(len(ids) > MAX_LENGTH for ids in result["input_ids"]):
            raise ValueError("A record exceeded the audited 4096-token limit")
        return result

    return checked


def evaluate(trainer, model, raw, run, output):
    groups = defaultdict(list)
    for index, (lang, task) in enumerate(zip(raw["lang"], raw["task"], strict=True)):
        groups[lang, task].append(index)
    validation = {f"{lang}_{task}": trainer.eval_dataset.select(ids) for (lang, task), ids in groups.items()}
    with model.disable_adapter():
        base = trainer.evaluate(eval_dataset=validation, metric_key_prefix="base")
    adapted = trainer.evaluate(eval_dataset=validation, metric_key_prefix="adapter")
    cells = {}
    for (lang, task), ids in groups.items():
        key = f"{lang}_{task}"
        cells[lang, task] = {
            "records": len(ids), "base_loss": base[f"base_{key}_loss"],
            "adapter_loss": adapted[f"adapter_{key}_loss"],
        }

    def aggregate(keys):
        rows = [cells[key] for key in keys]
        count = sum(row["records"] for row in rows)
        return {
            "records": count,
            **{field: sum(row["records"] * row[field] for row in rows) / count
               for field in ("base_loss", "adapter_loss")},
        }

    result = {
        "overall": aggregate(cells),
        "by_language": {lang: aggregate(key for key in cells if key[0] == lang)
                        for lang in sorted({key[0] for key in cells})},
        "by_task": {task: aggregate(key for key in cells if key[1] == task)
                    for task in sorted({key[1] for key in cells})},
        "by_language_task": {f"{lang}_{task}": row for (lang, task), row in cells.items()},
    }
    run.log({f"k6/overall/{key}": value for key, value in result["overall"].items()})
    (output / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")


def run_gpu(args):
    verified = json.loads((args.model / "verified-model.json").read_text())
    if verified["revision"] != REVISION or (args.model / "model.safetensors").stat().st_size != verified["weights_bytes"]:
        raise RuntimeError("The local snapshot differs from the verified 12B model")
    # Loading Unsloth patches the trainer libraries before they are imported.
    model, processor, tokenizer, quantized_layers, trainable = load_model(args.model)
    from datasets import Dataset
    from importlib.metadata import version
    from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict
    import torch
    from transformers import Trainer
    from trl import SFTConfig, SFTTrainer
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    pilot, evaluation = args.mode == "pilot", args.mode == "evaluate"
    encode = check_encoding(encoder(tokenizer))
    data, raw_val = {}, None
    for split in (("validation",) if evaluation else ROWS):
        raw = Dataset.from_generator(records, gen_kwargs={"root": args.data, "split": split})
        if len(raw) != ROWS[split]:
            raise ValueError(f"Expected {ROWS[split]} {split} rows, got {len(raw)}")
        if split == "validation":
            if not evaluation:
                raw = select_rows(raw, 3 if pilot else 40, include_longest=pilot)
            raw_val = raw
        elif pilot:
            raw = select_rows(raw, 160, include_longest=True)
        data[split] = raw.map(encode, batched=True, remove_columns=raw.column_names, desc=f"Encode {split}")

    cadence = PILOT_STEPS if pilot else 0.25
    args.output.mkdir(parents=True, exist_ok=True)
    training = SFTConfig(
        output_dir=str(args.output), run_name=args.run_id,
        max_length=MAX_LENGTH, packing=not evaluation, packing_strategy="bfd", eval_packing=False,
        bf16=True, gradient_checkpointing=not evaluation, optim="adamw_8bit",
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=4, learning_rate=2e-5, weight_decay=0.001,
        warmup_steps=5, lr_scheduler_type="linear", num_train_epochs=1,
        max_steps=PILOT_STEPS if pilot else -1, seed=SEED, data_seed=SEED,
        eval_strategy="no" if evaluation else "steps", eval_steps=cadence,
        save_strategy="no" if evaluation else "steps", save_steps=cadence,
        logging_steps=1 if pilot else 10, prediction_loss_only=True,
        include_num_input_tokens_seen="non_padding", report_to=["wandb"],
    )
    if evaluation:
        trainer = Trainer(
            model=model, processing_class=tokenizer, args=training,
            data_collator=DataCollatorForLanguageModeling(pad_token_id=tokenizer.pad_token_id),
            eval_dataset=data["validation"],
        )
    else:
        trainer = SFTTrainer(
            model=model, processing_class=tokenizer, args=training,
            train_dataset=data["train"], eval_dataset=data["validation"],
        )
        check_packing(trainer, pilot)

    provenance = {
        "model": MODEL, "revision": REVISION, "official_recipe_commit": RECIPE,
        "weights_sha256": verified["weights_sha256"], "data_sha256": MANIFEST_HASHES,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "code_revision": os.environ["K6_CODE_REVISION"], "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "versions": {name: version(name) for name in ("unsloth", "unsloth-zoo", "torch", "transformers",
                                                      "trl", "bitsandbytes", "datasets", "wandb")},
        "quantized_language_layers": quantized_layers, "trainable_parameters": sum(trainable.values()),
        "trainable_names": sorted(trainable), "training_args": trainer.args.to_dict(),
        "encoded_train_rows": len(data["train"]) if not evaluation else 0,
        "training_packs": len(trainer.train_dataset) if not evaluation else 0,
        "eval_examples": len(data["validation"]), "resume_checkpoint": args.resume,
    }
    (args.output / "manifest.json").write_text(json.dumps(provenance, indent=2, default=str) + "\n")

    with tracker(args.output, args.run_id, args.mode, args.resume) as run:
        if evaluation:
            weights = load_peft_weights(str(args.adapter), device="cpu")
            if not weights or set_peft_model_state_dict(model, weights).unexpected_keys:
                raise RuntimeError("Could not load the trained adapter for evaluation")
            evaluate(trainer, model, raw_val, run, args.output)
            return
        result = trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
        if not math.isfinite(result.training_loss) or result.training_loss <= 0:
            raise RuntimeError(f"Invalid training loss: {result.training_loss}")
        result.metrics["train_peak_reserved_gib"] = torch.cuda.max_memory_reserved() / (1 << 30)
        trainer.save_metrics("train", result.metrics)
        trainer.save_state()
        adapter = args.output / "final_adapter"
        trainer.save_model(str(adapter))
        processor.save_pretrained(str(adapter))
        tokenizer.save_pretrained(str(adapter))
        if not load_peft_weights(str(adapter), device="cpu"):
            raise RuntimeError("Saved adapter weights could not be loaded")


def main():
    args = parse_args()
    check_manifests(args.data)
    if args.mode == "audit":
        audit(args)
    else:
        run_gpu(args)


if __name__ == "__main__":
    main()

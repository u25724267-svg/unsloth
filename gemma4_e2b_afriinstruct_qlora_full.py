#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-only
"""Prepare data, qualify packing, and train an Unsloth AfriInstruct QLoRA adapter."""

import argparse
import hashlib
import json
import os
from bisect import bisect_left
from math import ceil
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from gemma4_e2b_afriinstruct_qlora_smoke import (
    INSTRUCTION, MODEL, RESPONSE, REVISION, ROOT, SAMPLES, SEED, SOURCE, encode,
)


CONTEXT = 4096
STEPS = 1000
ACCUMULATION = 4
CANDIDATES = 220_000
MODEL_VARIANTS = {
    "e2b": (MODEL, REVISION),
    "e4b": ("unsloth/gemma-4-E4B-it-unsloth-bnb-4bit", "db0150b847c830b7a96e94c5da9105add367fa7a"),
}
DATA_DIR = ROOT / "unsloth_setup_files" / "afriinstruct_qlora_full_4096"
OUTPUT_DIR = ROOT / "outputs" / "gemma4-e2b-afriinstruct-qlora-1k"


def token_features():
    from datasets import Features, Sequence, Value

    return Features({"input_ids": Sequence(Value("int32")), "token_type_ids": Sequence(Value("int8"))})


def tokenize(rows, tokenizer):
    ids = encode(rows, tokenizer)
    if any(row[0] != tokenizer.bos_token_id or row.count(tokenizer.bos_token_id) != 1 for row in ids):
        raise ValueError("Expected exactly one BOS token per conversation")
    kept = [row for row in ids if len(row) <= CONTEXT]
    return {"input_ids": kept, "token_type_ids": [[0] * len(row) for row in kept]}, len(ids) - len(kept)


def save_prepared(data_dir, train, validation, audit):
    from datasets import Dataset

    data_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".qlora-full-", dir=data_dir.parent) as temporary:
        result = Path(temporary) / "prepared"
        Dataset.from_dict(train, features=token_features()).shuffle(seed=SEED).flatten_indices().save_to_disk(result / "train")
        Dataset.from_dict(validation, features=token_features()).save_to_disk(result / "validation")
        (result / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        os.rename(result, data_dir)
    print(f"Prepared {audit['train_rows']:,} training rows and {audit['validation_rows']:,} validation rows in {data_dir}")


def prepare_parquet(data_dir, parquet_dir, tokenizer, model_name, revision):
    from pyarrow.parquet import ParquetFile

    source_audit = json.loads((parquet_dir / "audit.json").read_text())
    splits = {}
    audit = {
        "model": model_name, "revision": revision, "template": "gemma-4", "seed": SEED,
        "max_length": CONTEXT, "parquet_sha256": {},
    }
    for split in ("train", "validation"):
        path = parquet_dir / f"{split}.parquet"
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != source_audit["parquet_sha256"][split]:
            raise ValueError(f"SHA-256 mismatch for {path}")
        data = {"input_ids": [], "token_type_ids": []}
        with ParquetFile(path) as parquet:
            for batch in parquet.iter_batches(batch_size=512, columns=["messages"]):
                encoded, dropped = tokenize(batch.to_pylist(), tokenizer)
                if dropped:
                    raise ValueError(f"{path} contains conversations longer than {CONTEXT} tokens")
                for column in data:
                    data[column].extend(encoded[column])
        if len(data["input_ids"]) != source_audit["splits"][split]["rows"]:
            raise ValueError(f"Row count differs from the source audit for {path}")
        splits[split] = data
        audit["parquet_sha256"][split] = digest
        audit[f"{split}_source"] = str(path)
        audit[f"{split}_rows"] = len(data["input_ids"])
    save_prepared(data_dir, splits["train"], splits["validation"], audit)


def prepare(data_dir, parquet_dir=None, variant="e2b"):
    from unsloth.chat_templates import get_chat_template
    from pyarrow.parquet import ParquetFile
    from transformers import AutoTokenizer

    if data_dir.exists():
        raise FileExistsError(f"Prepared data directory already exists: {data_dir}")
    model_name, revision = MODEL_VARIANTS[variant]
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    tokenizer = get_chat_template(tokenizer, chat_template="gemma-4", patch_saving=False)
    if parquet_dir is not None:
        prepare_parquet(data_dir, parquet_dir, tokenizer, model_name, revision)
        return

    path = SOURCE / "studio_train_4096.parquet"
    rng = Random(SEED)
    train = {"input_ids": [], "token_type_ids": []}
    excluded = 0
    with ParquetFile(path) as parquet:
        source_count = parquet.metadata.num_rows
        selected = sorted(rng.sample(range(source_count), CANDIDATES))
        offset = start = 0
        for group_id in range(parquet.num_row_groups):
            end = offset + parquet.metadata.row_group(group_id).num_rows
            stop = bisect_left(selected, end, lo=start)
            if start != stop:
                group = parquet.read_row_group(group_id, columns=["messages"])
                rows = group.take([i - offset for i in selected[start:stop]]).to_pylist()
                for i in range(0, len(rows), 512):
                    encoded, dropped = tokenize(rows[i:i + 512], tokenizer)
                    excluded += dropped
                    for column in train:
                        train[column].extend(encoded[column])
            start, offset = stop, end
            if (group_id + 1) % 50 == 0:
                print(f"Read {group_id + 1}/{parquet.num_row_groups} row groups, encoded {len(train['input_ids']):,} rows", flush=True)

    dev_path = SAMPLES / "validation.jsonl"
    dev_rows = [json.loads(line) for line in dev_path.read_text().splitlines()]
    validation, dropped = tokenize(dev_rows, tokenizer)
    if len(dev_rows) != 1000 or dropped:
        raise ValueError("Expected all 1,000 frozen validation rows to fit")

    audit = {
        "model": model_name, "revision": revision, "template": "gemma-4", "seed": SEED,
        "max_length": CONTEXT, "train_source": str(path), "train_source_rows": source_count,
        "train_candidates": CANDIDATES, "train_rows": len(train["input_ids"]),
        "over_context_rows": excluded, "validation_source": str(dev_path), "validation_rows": len(dev_rows),
    }
    save_prepared(data_dir, train, validation, audit)


def run(data_dir, output_dir, qualify=False, resume=None, epochs=None, variant="e2b"):
    from unsloth import FastModel
    from unsloth.chat_templates import get_chat_template, train_on_responses_only
    import torch
    from datasets import load_from_disk
    from trl import SFTConfig, SFTTrainer

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expose one BF16-capable CUDA GPU with CUDA_VISIBLE_DEVICES")
    steps = -1 if epochs is not None else (8 if qualify else STEPS)
    model_name, revision = MODEL_VARIANTS[variant]
    if resume is None and output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"{output_dir} already contains a run. Supply a checkpoint to resume or choose a new output directory.")
    if resume is not None:
        for name in ("trainer_state.json", "optimizer.pt", "scheduler.pt", "adapter_model.safetensors"):
            if not (resume / name).is_file():
                raise ValueError(f"Incomplete checkpoint: {resume / name}")
        state = json.loads((resume / "trainer_state.json").read_text())
    audit = json.loads((data_dir / "audit.json").read_text())
    if (audit["model"], audit["revision"], audit["max_length"], audit["seed"]) != (model_name, revision, CONTEXT, SEED):
        raise ValueError("Prepared data does not match the pinned QLoRA run settings")
    train_set = load_from_disk(data_dir / "train")
    eval_set = load_from_disk(data_dir / "validation")
    if qualify:
        eval_set = eval_set.select(range(64))

    model, processor = FastModel.from_pretrained(
        model_name=model_name, revision=revision, use_exact_model_name=True, max_seq_length=CONTEXT,
        dtype=torch.bfloat16, load_in_4bit=True, load_in_16bit=False, full_finetuning=False,
    )
    model = FastModel.get_peft_model(
        model, finetune_vision_layers=False, finetune_audio_layers=False,
        finetune_language_layers=True, finetune_attention_modules=True, finetune_mlp_modules=True,
        r=8, lora_alpha=8, lora_dropout=0, bias="none", random_state=SEED,
    )
    if not any(param.__class__.__name__ == "Params4bit" for param in model.parameters()):
        raise RuntimeError("Expected bitsandbytes 4-bit base weights")
    model.peft_config["default"].revision = revision
    processor = get_chat_template(processor, chat_template="gemma-4")
    tokenizer = getattr(processor, "tokenizer", processor)
    interval = steps if qualify else 100
    trainer = SFTTrainer(
        model=model, processing_class=tokenizer, train_dataset=train_set, eval_dataset=eval_set,
        args=SFTConfig(
            output_dir=str(output_dir), max_length=CONTEXT, packing=True, packing_strategy="bfd", eval_packing=False,
            bf16=True, per_device_train_batch_size=1, gradient_accumulation_steps=ACCUMULATION,
            per_device_eval_batch_size=4, max_steps=steps, num_train_epochs=epochs or 3,
            warmup_steps=5 if epochs is not None else (1 if qualify else 50),
            learning_rate=2e-5, optim="adamw_8bit", weight_decay=0.001, lr_scheduler_type="linear",
            logging_steps=1 if qualify else 10, seed=SEED, data_seed=SEED,
            eval_strategy="steps", eval_steps=interval, eval_on_start=not qualify,
            save_strategy="steps", save_steps=interval,
            save_total_limit=3, prediction_loss_only=True, include_num_input_tokens_seen="non_padding",
            report_to="none",
        ),
    )
    if not trainer.args.packing or "seq_lengths" not in trainer.train_dataset.column_names:
        raise RuntimeError("Unsloth did not enable boundary-aware packing")
    trainer = train_on_responses_only(trainer, instruction_part=INSTRUCTION, response_part=RESPONSE)
    pack_count = len(trainer.train_dataset)
    if epochs is None and pack_count < STEPS * ACCUMULATION:
        raise RuntimeError("Insufficient packed batches for the step budget without replaying examples")
    expected_steps = ceil(pack_count / ACCUMULATION) * epochs if epochs is not None else steps
    if resume is not None and (state["max_steps"] != expected_steps or state["global_step"] >= expected_steps):
        raise ValueError(f"Checkpoint must be from an unfinished {expected_steps}-step run")
    for index in range(min(16, len(trainer.train_dataset))):
        row = trainer.train_dataset[index]
        offset = 0
        for length in row["seq_lengths"]:
            labels = row["labels"][offset:offset + length]
            if labels[0] != -100 or all(label == -100 for label in labels):
                raise RuntimeError("A packed conversation has unexpected assistant labels")
            offset += length
    print(f"Ready: {pack_count:,} packs, {len(trainer.eval_dataset):,} validation rows, {expected_steps:,} optimizer steps", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    report = {"data": audit, "train_packs": pack_count, "optimizer_steps": expected_steps, "training_args": trainer.args.to_dict()}
    (output_dir / "run_config.json").write_text(json.dumps(report, indent=2) + "\n")
    torch.cuda.reset_peak_memory_stats()
    result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    result.metrics["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    result.metrics["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    trainer.save_metrics("train", result.metrics)
    trainer.save_state()
    trainer.save_model(str(output_dir / "final_adapter"))
    processor.save_pretrained(str(output_dir / "final_adapter"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "qualify", "train"])
    parser.add_argument("--variant", choices=MODEL_VARIANTS, default="e2b")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--parquet-dir", type=Path, help="Prepare from an audited train.parquet and validation.parquet")
    parser.add_argument("--epochs", type=int, help="Train for this many full passes instead of 1,000 updates")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    args = parser.parse_args()
    if args.parquet_dir is not None and args.mode != "prepare":
        parser.error("--parquet-dir applies only to prepare")
    if args.epochs is not None and (args.mode != "train" or args.epochs < 1):
        parser.error("--epochs requires train mode and a positive number of epochs")
    if args.variant == "e4b":
        if args.data_dir == DATA_DIR:
            parser.error("E4B requires a separate --data-dir")
        if args.mode == "prepare" and args.parquet_dir is None:
            parser.error("E4B preparation requires --parquet-dir")
        if args.mode != "prepare" and args.output_dir is None:
            parser.error("E4B training and qualification require --output-dir")
    if args.mode == "prepare":
        prepare(args.data_dir, args.parquet_dir, args.variant)
    else:
        qualify = args.mode == "qualify"
        destination = OUTPUT_DIR.with_name(OUTPUT_DIR.name + "-qualification") if qualify else OUTPUT_DIR
        run(args.data_dir, args.output_dir or destination, qualify, args.resume_from_checkpoint, args.epochs, args.variant)

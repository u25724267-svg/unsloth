#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-only
# Adapted from Unsloth's Gemma 4 E2B Text notebook export.
"""Prepare and run the Unsloth-first AfriInstruct QLoRA pilot."""

import argparse
import json
from collections import Counter, defaultdict, deque
from pathlib import Path
from random import Random


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "unsloth_setup_files" / "afriinstruct_full_studio_4096"
SAMPLES = ROOT / "unsloth_setup_files" / "afriinstruct_qlora_smoke_1024"
MODEL = "unsloth/gemma-4-E2B-it-unsloth-bnb-4bit"
REVISION = "0ae102ac289cc3f17500a607ad817849778b8ba7"
SEED = 3407
CONTEXT = 1024
INSTRUCTION = "<|turn>user\n"
RESPONSE = "<|turn>model\n"


def encode(rows, tokenizer):
    rendered = tokenizer.apply_chat_template(
        [row["messages"] for row in rows], tokenize=False, add_generation_prompt=False
    )
    bos = tokenizer.bos_token
    rendered = [bos + text.removeprefix(bos) for text in rendered]
    return tokenizer(rendered, add_special_tokens=False, return_attention_mask=False)["input_ids"]


def sample_split(split, size, tokenizer):
    from pyarrow.parquet import ParquetFile

    random = Random(SEED)
    strata = defaultdict(list)
    excluded = Counter()
    with ParquetFile(SOURCE / f"studio_{split}_4096.parquet") as parquet:
        # Draw candidates across all row groups since the archive is organized by language and task.
        candidates_per_group = max(192, 4 * size // parquet.num_row_groups)
        offset = 0
        for index in range(parquet.num_row_groups):
            group = parquet.read_row_group(index, columns=["messages", "lang", "task", "source"])
            positions = random.sample(range(len(group)), min(len(group), candidates_per_group))
            rows = group.take(positions).to_pylist()
            for pos, row, ids in zip(positions, rows, encode(rows, tokenizer), strict=True):
                key = (row["lang"], row["task"])
                if len(ids) > CONTEXT:
                    excluded[key] += 1
                    continue
                if ids[0] != tokenizer.bos_token_id or ids.count(tokenizer.bos_token_id) != 1:
                    raise ValueError(f"Expected one BOS in {split} row {offset + pos}")
                row.update(source_row=offset + pos, rendered_tokens=len(ids))
                strata[key].append(row)
            offset += len(group)

    keys = list(strata)
    random.shuffle(keys)
    for rows in strata.values():
        random.shuffle(rows)
    active = deque(keys)
    selected = []
    while active and len(selected) < size:
        key = active.popleft()
        selected.append(strata[key].pop())
        if strata[key]:
            active.append(key)
    if len(selected) != size:
        raise ValueError(f"Found only {len(selected)} eligible {split} rows")
    random.shuffle(selected)

    def counts_by_stratum(counts):
        return [{"lang": lang, "task": task, "rows": n} for (lang, task), n in counts.items()]

    return selected, {
        "selected": counts_by_stratum(Counter((row["lang"], row["task"]) for row in selected)),
        "over_limit_candidates": counts_by_stratum(excluded),
        "over_limit_count": sum(excluded.values()),
        "max_selected_tokens": max(row["rendered_tokens"] for row in selected),
    }


def prepare():
    from unsloth.chat_templates import get_chat_template
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    tokenizer = get_chat_template(tokenizer, chat_template="gemma-4", patch_saving=False)
    SAMPLES.mkdir(parents=True, exist_ok=True)
    audit = {"model": MODEL, "revision": REVISION, "seed": SEED, "max_length": CONTEXT, "splits": {}}
    for split, size in [("train", 3000), ("validation", 1000)]:
        rows, stats = sample_split(split, size, tokenizer)
        (SAMPLES / f"{split}.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        audit["splits"][split] = stats
        print(f"{split}: {len(rows)} examples across {len(stats['selected'])} language/task pairs", flush=True)
    (SAMPLES / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")


def train(output_dir):
    from unsloth import FastModel
    from unsloth.chat_templates import get_chat_template, train_on_responses_only
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Choose an empty output directory. {output_dir} already contains a run.")

    model, processor = FastModel.from_pretrained(
        model_name=MODEL, revision=REVISION, use_exact_model_name=True,
        max_seq_length=CONTEXT, dtype=torch.bfloat16,
        load_in_4bit=True, load_in_16bit=False, full_finetuning=False,
    )
    model = FastModel.get_peft_model(
        model, finetune_vision_layers=False, finetune_audio_layers=False,
        finetune_language_layers=True, finetune_attention_modules=True, finetune_mlp_modules=True,
        r=8, lora_alpha=8, lora_dropout=0, bias="none", random_state=SEED,
    )
    if not any(param.__class__.__name__ == "Params4bit" for param in model.parameters()):
        raise RuntimeError("Expected bitsandbytes 4-bit base weights")
    processor = get_chat_template(processor, chat_template="gemma-4")
    tokenizer = getattr(processor, "tokenizer", processor)
    splits = {}
    for split in ("train", "validation"):
        rows = [json.loads(line) for line in (SAMPLES / f"{split}.jsonl").read_text().splitlines()]
        ids = encode(rows, tokenizer)
        if any(len(tokens) != row["rendered_tokens"] or len(tokens) > CONTEXT
               for tokens, row in zip(ids, rows, strict=True)):
            raise RuntimeError(f"The {split} sample lengths changed after loading the model")
        splits[split] = Dataset.from_dict({"input_ids": ids, "token_type_ids": [[0] * len(row) for row in ids]})

    trainer = SFTTrainer(
        model=model, processing_class=tokenizer,
        train_dataset=splits["train"], eval_dataset=splits["validation"],
        args=SFTConfig(
            output_dir=str(output_dir), max_length=CONTEXT, packing=False, padding_free=False,
            bf16=True, per_device_train_batch_size=1, gradient_accumulation_steps=4,
            per_device_eval_batch_size=4, max_steps=60, warmup_steps=5, learning_rate=2e-4,
            logging_steps=1, optim="adamw_8bit", weight_decay=0.001, lr_scheduler_type="linear",
            seed=SEED, eval_strategy="steps", eval_steps=60, save_strategy="steps", save_steps=60,
            prediction_loss_only=True, include_num_input_tokens_seen="non_padding", report_to="none",
        ),
    )
    trainer = train_on_responses_only(trainer, instruction_part=INSTRUCTION, response_part=RESPONSE)
    for dataset in (trainer.train_dataset, trainer.eval_dataset):
        if len(dataset) == 0 or all(label == -100 for label in dataset[0]["labels"]):
            raise RuntimeError("Expected supervised assistant tokens")
    result = trainer.train()
    trainer.save_metrics("train", result.metrics)
    trainer.save_state()
    trainer.save_model(str(output_dir / "final_adapter"))
    processor.save_pretrained(str(output_dir / "final_adapter"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "train"])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "gemma4-e2b-afriinstruct-qlora-smoke")
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare()
    else:
        train(args.output_dir)

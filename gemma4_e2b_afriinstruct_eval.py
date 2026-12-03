#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-only
"""Generate QLoRA predictions and score them with NeMo AutoModel's AfriInstruct harness."""

import argparse
import hashlib
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

from gemma4_e2b_afriinstruct_qlora_smoke import MODEL, REVISION, ROOT


AUTOMODEL = ROOT.parent / "Automodel"
BENCHMARK = AUTOMODEL / "kseries-benchmark" / "benchmarks" / "afriinstruct-paper"
HISTORICAL_BASE = "google/gemma-4-E2B-it"
HISTORICAL_REVISION = "9dbdf8a839e4e9e0eb56ed80cc8886661d3817cf"
ADAPTER = ROOT / "outputs" / "gemma4-e2b-afriinstruct-qlora-1k" / "final_adapter"
MAX_NEW_TOKENS = 128
TOPIC_MATCHING = "canonical"

sys.path.insert(0, str(AUTOMODEL))
from tools import afriinstruct_benchmark as benchmark


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_suite(pilot):
    files = sorted(BENCHMARK.glob("benchmark*.json"))
    records = benchmark.load_benchmarks(files)
    if len(files) != 7 or len(records) != 4946:
        raise ValueError(f"Expected seven files and 4,946 unique records, found {len(files)} and {len(records)}")
    if pilot:
        by_task_language = {}
        for record in sorted(records, key=lambda row: row["record_id"]):
            by_task_language.setdefault((record["task"], record["lang"]), record)
        records = list(by_task_language.values())
    return files, records


def generate(args):
    from unsloth import FastModel

    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, GenerationConfig

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expose one BF16-capable GPU with CUDA_VISIBLE_DEVICES")

    files, records = load_suite(args.pilot)
    adapter = ADAPTER if args.arm == "adapter" else None
    if adapter:
        config = json.loads((adapter / "adapter_config.json").read_text())
        if (config["base_model_name_or_path"], config["revision"]) != (MODEL, REVISION):
            raise ValueError("Adapter metadata does not match the pinned 4-bit base")

    stop_config = GenerationConfig.from_pretrained(
        HISTORICAL_BASE, revision=HISTORICAL_REVISION, local_files_only=True,
    )
    provenance = {
        "benchmark_sha256": {path.name: sha256(path) for path in files},
        "record_ids_sha256": hashlib.sha256("\n".join(r["record_id"] for r in records).encode()).hexdigest(),
        "scorer_sha256": sha256(AUTOMODEL / "tools" / "afriinstruct_benchmark.py"),
        "generator_sha256": sha256(ROOT / "gemma4_e2b_afriinstruct_eval.py"),
        "model": MODEL,
        "revision": REVISION,
        "arm": args.arm,
        "adapter_sha256": sha256(adapter / "adapter_model.safetensors") if adapter else None,
        "processor": HISTORICAL_BASE,
        "processor_revision": HISTORICAL_REVISION,
        "prefix": benchmark.PAPER_PREFIX,
        "dtype": "bfloat16",
        "attention": "sdpa",
        "do_sample": False,
        "batch_size": 1,
        "max_new_tokens": MAX_NEW_TOKENS,
        "eos_token_id": stop_config.eos_token_id,
        "versions": {name: version(name) for name in ("torch", "transformers", "peft", "bitsandbytes")},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = args.output.with_suffix(".manifest.json")
    if manifest.exists():
        if json.loads(manifest.read_text()) != provenance:
            raise ValueError(f"Existing predictions use a different configuration: {manifest}")
    elif args.output.exists():
        raise ValueError(f"Existing predictions have no manifest: {args.output}")
    else:
        manifest.write_text(json.dumps(provenance, indent=2) + "\n")
    completed = benchmark.load_predictions(args.output)
    if completed.keys() - {r["record_id"] for r in records}:
        raise ValueError("Existing predictions include IDs outside the selected benchmark")
    pending = [record for record in records if record["record_id"] not in completed]
    print(f"{args.arm}: {len(completed)}/{len(records)} ready, {len(pending)} remaining", flush=True)
    if not pending:
        return

    processor = AutoProcessor.from_pretrained(
        HISTORICAL_BASE, revision=HISTORICAL_REVISION, local_files_only=True,
    )
    model, _ = FastModel.from_pretrained(
        model_name=MODEL, revision=REVISION, use_exact_model_name=True,
        dtype=torch.bfloat16, load_in_4bit=True, max_seq_length=4096,
        local_files_only=True, attn_implementation="sdpa", device_map={"": "cuda:0"},
    )
    if not getattr(model, "is_loaded_in_4bit", False):
        raise RuntimeError("Expected the pinned base to load in bitsandbytes 4-bit precision")
    if adapter:
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    FastModel.for_inference(model)
    model.eval()
    eos_ids = stop_config.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]

    with args.output.open("a", encoding="utf-8") as handle, torch.inference_mode():
        for index, record in enumerate(pending, start=len(completed) + 1):
            messages = [{"role": "user", "content": [
                {"type": "text", "text": benchmark.build_prompt(record["instruction"])},
            ]}]
            inputs = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True,
            ).to("cuda:0")
            input_length = inputs["input_ids"].shape[-1]
            started = time.perf_counter()
            tokens = model.generate(
                **inputs, do_sample=False, num_beams=1, max_new_tokens=MAX_NEW_TOKENS,
                eos_token_id=eos_ids, pad_token_id=stop_config.pad_token_id,
            )[0, input_length:].tolist()
            row = {
                **record,
                "model_label": args.arm,
                "base_model": MODEL,
                "checkpoint_path": str(adapter) if adapter else None,
                "prediction": processor.decode(tokens, skip_special_tokens=True).strip(),
                "input_tokens": input_length,
                "generated_tokens": len(tokens),
                "eos_reached": any(token in eos_ids for token in tokens),
                "hit_token_limit": len(tokens) >= MAX_NEW_TOKENS,
                "latency_seconds": time.perf_counter() - started,
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            if args.pilot or index % 25 == 0 or index == len(records):
                print(f"{args.arm}: {index}/{len(records)}", flush=True)


def score(args):
    _, records = load_suite(args.pilot)
    predictions = benchmark.load_predictions(args.predictions)
    expected = {r["record_id"] for r in records}
    if predictions.keys() != expected:
        raise ValueError(f"Prediction coverage mismatch: {len(expected - predictions.keys())} missing, "
                         f"{len(predictions.keys() - expected)} unexpected")
    result = benchmark.score_records(records, predictions, topic_matching=TOPIC_MATCHING)
    report = json.dumps(result, indent=2, sort_keys=True) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report)
    print(report, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(required=True)
    generator = subparsers.add_parser("generate")
    generator.add_argument("--arm", required=True, choices=("base", "adapter"))
    generator.set_defaults(run=generate)
    scorer = subparsers.add_parser("score")
    scorer.add_argument("--predictions", type=Path, required=True)
    scorer.set_defaults(run=score)
    for command in (generator, scorer):
        command.add_argument("--pilot", action="store_true")
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

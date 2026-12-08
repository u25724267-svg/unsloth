#!/usr/bin/env python3
"""Prepare a single assistant-labeled K6 dataset for Tiny Aya Base and Earth."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory


RECIPE_PATH = Path(__file__).with_name("recipe.json")
TURN_MARKERS = (
    "<|START_OF_TURN_TOKEN|>",
    "<|CHATBOT_TOKEN|>",
    "<|START_RESPONSE|>",
    "<|END_RESPONSE|>",
    "<|END_OF_TURN_TOKEN|>",
)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def assistant_labels(ids, messages, markers):
    turn, assistant, start, end, end_turn = markers
    starts = [index for index, token in enumerate(ids) if token == start]
    ends = [index for index, token in enumerate(ids) if token == end]
    assistant_count = sum(msg["role"] == "assistant" for msg in messages)
    if not starts or len(starts) != len(ends) or len(starts) != assistant_count:
        raise ValueError("Unexpected number of assistant spans in the rendered conversation")

    labels = [-100] * len(ids)
    previous_end = -1
    for left, right in zip(starts, ends, strict=True):
        if (
            left < 2
            or ids[left - 2 : left] != [turn, assistant]
            or not previous_end < left < right < len(ids) - 1
            or ids[right + 1] != end_turn
        ):
            raise ValueError("Unexpected Tiny Aya assistant or end-of-turn markers")
        labels[left + 1 : right + 2] = ids[left + 1 : right + 2]
        previous_end = right
    return labels


def prepare_split(source, destination, tokenizer, backend, markers, cap):
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema([("input_ids", pa.list_(pa.int32())), ("labels", pa.list_(pa.int32()))])
    counts = {"rows": 0, "excluded_over_length": 0, "input_tokens": 0, "supervised_tokens": 0}
    with pq.ParquetWriter(destination, schema) as output:
        for batch in pq.ParquetFile(source).iter_batches(batch_size=256, columns=["messages"]):
            conversations = batch.column(0).to_pylist()
            rendered = tokenizer.apply_chat_template(
                conversations, tokenize=False, add_generation_prompt=False
            )
            rows = []
            for messages, encoding in zip(
                conversations, backend.encode_batch(rendered, add_special_tokens=False), strict=True
            ):
                ids = encoding.ids
                if len(ids) > cap:
                    counts["excluded_over_length"] += 1
                    continue
                try:
                    labels = assistant_labels(ids, messages, markers)
                except ValueError as error:
                    row = counts["rows"] + counts["excluded_over_length"] + 1
                    raise ValueError(f"{source.name} row {row}: {error}") from error
                rows.append({"input_ids": ids, "labels": labels})
                counts["rows"] += 1
                counts["input_tokens"] += len(ids)
                counts["supervised_tokens"] += sum(label != -100 for label in labels)
            if rows:
                output.write_table(pa.Table.from_pylist(rows, schema=schema))
    if counts["rows"] == 0:
        raise ValueError(f"No eligible conversations in {source}")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Directory of original K6 Parquets")
    parser.add_argument("--base-snapshot", type=Path, required=True)
    parser.add_argument("--earth-snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for shared Parquets")
    args = parser.parse_args()

    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    recipe = json.loads(RECIPE_PATH.read_text())
    snapshots = {"base": args.base_snapshot, "earth": args.earth_snapshot}
    for variant, snapshot in snapshots.items():
        if snapshot.name != recipe["models"][variant]["revision"]:
            raise ValueError(f"Expected the pinned {variant} snapshot from {RECIPE_PATH.name}")
    if args.output.exists():
        raise FileExistsError(args.output)

    tokenizer = AutoTokenizer.from_pretrained(
        args.earth_snapshot, local_files_only=True, trust_remote_code=False
    )
    tokenizer.chat_template = tokenizer.get_chat_template()
    backends = {
        variant: Tokenizer.from_file(str(snapshot / "tokenizer.json"))
        for variant, snapshot in snapshots.items()
    }
    backend = backends["earth"]
    base_vocab = backends["base"].get_vocab()
    earth_vocab = backend.get_vocab()
    if not base_vocab.items() <= earth_vocab.items():
        raise ValueError("Base's existing tokens must keep their IDs in Earth")
    base_embedding_size = json.loads((args.base_snapshot / "config.json").read_text())["vocab_size"]
    earth_only = {token: earth_vocab[token] for token in sorted(earth_vocab.keys() - base_vocab.keys())}
    added_tokens = backend.get_added_tokens_decoder()
    if any(
        token_id >= base_embedding_size
        or token_id not in added_tokens
        or not added_tokens[token_id].special
        for token_id in earth_only.values()
    ):
        raise ValueError("Earth-only tokens must be special tokens in Base's unused embedding slots")
    markers = [backend.token_to_id(marker) for marker in TURN_MARKERS]
    if any(marker is None for marker in markers):
        raise ValueError("The pinned Aya tokenizer is missing an assistant turn marker")

    cap = recipe["request"]["max_seq_length"]
    sources = {split: args.source / f"{split}.parquet" for split in recipe["source_parquet"]}
    for split, source in sources.items():
        if sha256(source) != recipe["source_parquet"][split]["sha256"]:
            raise ValueError(f"Source checksum mismatch: {source}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    audit = {
        "models": recipe["models"],
        "source_mixture": recipe["source_mixture"],
        "source_parquet": recipe["source_parquet"],
        "max_seq_length": cap,
        "verified_tokenizer_models": sorted(backends),
        "earth_only_special_tokens": earth_only,
        "tokenizer_sha256": sha256(args.earth_snapshot / "tokenizer.json"),
        "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        "splits": {},
    }
    with TemporaryDirectory(dir=args.output.parent, prefix=".tiny-aya-k6-") as temporary:
        prepared = Path(temporary) / "prepared"
        prepared.mkdir()
        for split, source in sources.items():
            destination = prepared / f"{split}.parquet"
            counts = prepare_split(source, destination, tokenizer, backend, markers, cap)
            if counts["rows"] + counts["excluded_over_length"] != recipe["source_parquet"][split]["rows"]:
                raise ValueError(f"Source row count mismatch: {source}")
            audit["splits"][split] = {**counts, "sha256": sha256(destination)}
        (prepared / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        prepared.rename(args.output)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()

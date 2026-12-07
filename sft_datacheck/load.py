"""Read an SFT dataset into plain rows: the prompt text, the answer text, and any labels it carries.

Supported inputs: .jsonl / .json / .parquet files, directories of them (searched recursively), and
`hf:<dataset id>[:<config>][@<split>]` (needs the `datasets` package).

Supported row shapes (the first one that matches wins):
  messages / conversations / conversation / chat   list of {role|from, content|value}
  instruction (+ input) / output|response           Alpaca style
  prompt / completion|response|chosen
  inputs / targets                                  xP3 style
  question / answer,  user / answer|assistant
  text                                              a single string; split at a chat-template
                                                    assistant marker when one is present
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LANG_FIELDS = ("lang", "language", "lang_code", "language_code", "locale", "target_lang", "tgt_lang")
TASK_FIELDS = ("task", "task_type", "task_category", "category", "task_name", "source_task", "subtask")
DIRECTION_FIELDS = ("direction", "lang_pair", "language_pair", "translation_direction")
SOURCE_FIELDS = ("source", "dataset", "source_dataset", "origin", "subset")

USER_ROLES = {"user", "human", "prompter", "instruction", "input"}
ASSISTANT_ROLES = {"assistant", "gpt", "model", "bot", "output", "chatbot"}
PAIR_FIELDS = (("instruction", ("output", "response", "answer")),
               ("prompt", ("completion", "response", "chosen", "answer", "output")),
               ("inputs", ("targets", "target", "outputs")),
               ("question", ("answer", "response")),
               ("user", ("answer", "assistant", "response")),
               ("input", ("output", "target")),
               ("source", ("target",)))
# Where the answer starts inside a rendered chat string (Qwen/ChatML, Gemma, Llama-3, Llama-2, Alpaca).
ASSISTANT_MARKERS = re.compile(
    r"<\|im_start\|>assistant\s*|<start_of_turn>model\s*|<\|start_header_id\|>assistant<\|end_header_id\|>\s*"
    r"|\[/INST\]\s*|### Response:\s*")
TEMPLATE_TOKENS = re.compile(r"<\|im_start\|>(?:system|user|assistant)?|<\|start_header_id\|>\w+<\|end_header_id\|>"
                             r"|<\|[^|>]+\|>|<(?:start|end)_of_turn>(?:user|model)?|</?s>|\[/?INST\]|<think>\s*</think>")


@dataclass
class Row:
    idx: int
    prompt: str
    answer: str
    lang_label: str | None = None
    task_labels: list[str] = field(default_factory=list)
    direction_label: str | None = None
    source: str | None = None
    # filled in later
    det_prompt: Counter = field(default_factory=Counter)
    det_answer: Counter = field(default_factory=Counter)


class DataError(Exception):
    """The dataset cannot be read; the message says why in plain words."""


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):     # multimodal parts: [{"type": "text", "text": ...}, ...]
        return "\n".join(_text(p.get("text") if isinstance(p, dict) else p) for p in content)
    if isinstance(content, dict):
        return _text(content.get("text") or content.get("content") or content.get("value"))
    return str(content)


def _from_turns(turns: Any) -> tuple[str, str] | None:
    if not isinstance(turns, list) or not turns:
        return None
    user, assistant = [], []
    for t in turns:
        if not isinstance(t, dict):
            return None
        role = str(t.get("role") or t.get("from") or "").lower()
        content = _text(t.get("content", t.get("value", t.get("text"))))
        if role in USER_ROLES:
            user.append(content)
        elif role in ASSISTANT_ROLES:
            assistant.append(content)
        # system turns are left out: they are usually a fixed English preamble
    if not user and not assistant:
        return None
    return "\n".join(user), "\n".join(assistant)


def split_text(record: dict) -> tuple[str, str] | None:
    """(prompt, answer) from one record, or None when no known shape matches."""
    for key in ("messages", "conversations", "conversation", "chat", "dialogue"):
        if key in record:
            got = _from_turns(record[key])
            if got:
                return got
    for p_key, a_keys in PAIR_FIELDS:
        if isinstance(record.get(p_key), str):
            for a_key in a_keys:
                if isinstance(record.get(a_key), str):
                    prompt = record[p_key]
                    if p_key == "instruction" and isinstance(record.get("input"), str) and record["input"].strip():
                        prompt += "\n" + record["input"]
                    return prompt, record[a_key]
    if isinstance(record.get("text"), str):
        text = record["text"]
        parts = ASSISTANT_MARKERS.split(text, maxsplit=1)
        if len(parts) == 2:
            return TEMPLATE_TOKENS.sub(" ", parts[0]), TEMPLATE_TOKENS.sub(" ", parts[1])
        return "", TEMPLATE_TOKENS.sub(" ", text)
    return None


def _first(record: dict, keys: tuple[str, ...], override: str | None) -> str | None:
    for k in ((override,) if override else keys):
        v = record.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def to_row(idx: int, record: dict, lang_field: str | None = None, task_field: str | None = None) -> Row | None:
    got = split_text(record)
    if got is None:
        return None
    tasks = [str(record[k]).strip() for k in ((task_field,) if task_field else TASK_FIELDS)
             if isinstance(record.get(k), str) and record[k].strip()]
    source = _first(record, SOURCE_FIELDS, None)
    if source and source in (record.get("prompt"), record.get("input")):   # `source` used as a text field
        source = None
    return Row(idx=idx, prompt=got[0], answer=got[1], lang_label=_first(record, LANG_FIELDS, lang_field),
               task_labels=tasks, direction_label=_first(record, DIRECTION_FIELDS, None), source=source)


def _files(path: Path) -> list[Path]:
    if path.is_dir():
        files = sorted(p for p in path.rglob("*") if p.suffix in (".jsonl", ".json", ".parquet") and p.is_file())
        if not files:
            raise DataError(f"{path} holds no .jsonl, .json or .parquet files")
        return files
    if not path.exists():
        raise DataError(f"{path} does not exist")
    return [path]


def _records_from_file(path: Path) -> Iterator[dict]:
    if path.suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as e:
            raise DataError("reading .parquet needs pyarrow: pip install pyarrow") from e
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4096):
            yield from batch.to_pylist()
        return
    with path.open(encoding="utf-8") as f:
        first = f.read(1)
        while first and first.isspace():
            first = f.read(1)
        f.seek(0)
        if path.suffix == ".json" and first in "[{":
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                f.seek(0)          # a .json file that is really JSON lines
            else:
                if isinstance(data, dict):
                    data = next((v for v in data.values() if isinstance(v, list)), [data])
                yield from (r for r in data if isinstance(r, dict))
                return
        for n, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as e:
                    raise DataError(f"{path}, line {n}: not valid JSON ({e.msg})") from e
                if isinstance(rec, dict):
                    yield rec


def _records_from_hub(spec: str) -> Iterator[dict]:
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise DataError("reading hf:<dataset> needs the datasets package: pip install datasets") from e
    spec, _, split = spec.partition("@")
    name, _, config = spec.partition(":")
    yield from load_dataset(name, config or None, split=split or "train")


def iter_records(sources: list[str]) -> Iterator[dict]:
    for s in sources:
        if s.startswith("hf:"):
            yield from _records_from_hub(s[3:])
        else:
            for f in _files(Path(s).expanduser()):
                yield from _records_from_file(f)


def load_rows(sources: list[str], sample: int | None = None, seed: int = 0,
              lang_field: str | None = None, task_field: str | None = None) -> tuple[list[Row], dict]:
    """Rows plus load stats. `sample` keeps a seeded random subset (reservoir sampling)."""
    rng = random.Random(seed)
    rows: list[Row] = []
    seen = unreadable = 0
    keys_of_unreadable: Counter = Counter()
    for rec in iter_records(sources):
        row = to_row(seen, rec, lang_field, task_field)
        seen += 1
        if row is None:
            unreadable += 1
            keys_of_unreadable[",".join(sorted(rec)[:8])] += 1
            continue
        if sample is None or len(rows) < sample:
            rows.append(row)
        else:
            j = rng.randrange(seen)
            if j < sample:
                rows[j] = row
    if seen == 0:
        raise DataError("no records found")
    if unreadable > seen / 2:
        shapes = "; ".join(k for k, _ in keys_of_unreadable.most_common(3))
        raise DataError(f"{unreadable} of {seen} records have no prompt/answer text this tool can read. "
                        f"Fields seen: {shapes}. Supported shapes are listed in sft_datacheck/load.py; "
                        "token-id-only data must be decoded to text first.")
    rows.sort(key=lambda r: r.idx)
    return rows, {"records": seen, "unreadable": unreadable, "checked": len(rows), "sampled": sample is not None and seen > len(rows)}

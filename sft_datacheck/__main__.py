"""Check whether an SFT dataset covers the languages and task types the eval measures.

  python -m sft_datacheck data/train.jsonl
  python -m sft_datacheck data/ --target full-coverage-14 --out reports/my-data
  python -m sft_datacheck data/train.jsonl --eval-repo ~/afirka-llm-eval     # also screen for eval test data

Writes report.md (read this), report.json (for scripts / CI) and rows.jsonl (every row's language,
task type and flags) to --out. Exit code: 0 when nothing FAILs, 1 when something FAILs (or WARNs,
with --strict), 2 when the data or target cannot be read.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import yaml

from . import __version__
from . import checks as C
from . import langs as L
from .load import DataError, load_rows
from .report import console, markdown

HERE = Path(__file__).resolve().parent


def load_target(spec: str) -> dict:
    path = Path(spec).expanduser()
    if not path.suffix:
        path = HERE / "targets" / f"{spec}.yaml"
    if not path.is_file():
        known = ", ".join(p.stem for p in sorted((HERE / "targets").glob("*.yaml")))
        raise DataError(f"target '{spec}' not found (built in: {known}; or pass a .yaml path)")
    target = yaml.safe_load(path.read_text(encoding="utf-8"))
    target["languages"] = [L.normalise(c) for c in target["languages"]]
    target["also_ok"] = [L.normalise(c) for c in target.get("also_ok", [])]
    return target


def git_version() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True,
                             text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        sha = ""
    return f"{__version__}" + (f" ({sha})" if sha else "")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m sft_datacheck", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", nargs="+", help="JSONL / JSON / parquet files or folders, or hf:<dataset>[:config][@split]")
    p.add_argument("--target", default="full-coverage-14", help="built-in target name or a .yaml path")
    p.add_argument("--out", type=Path, help="report folder (default: datacheck-<data name>)")
    p.add_argument("--no-lid", action="store_true", help="skip language ID: trust the dataset's language labels")
    p.add_argument("--lid-model", help="local path to a GlotLID model.bin (default: download cis-lmu/glotlid)")
    p.add_argument("--lang-field", help="field holding each row's language (default: lang, language, ...)")
    p.add_argument("--task-field", help="field holding each row's task (default: task, task_type, category, ...)")
    p.add_argument("--sample", type=int, help="check a seeded random sample of this many rows (faster)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-repo", type=Path, help="afirka-llm-eval checkout: also screen for eval test items "
                   "in the data (needs its venv, the benchmark data, and HF_TOKEN for FLORES)")
    p.add_argument("--strict", action="store_true", help="exit 1 on WARN as well as FAIL")
    a = p.parse_args(argv)

    try:
        target = load_target(a.target)
        print(f"reading {', '.join(a.data)} ...", file=sys.stderr)
        rows, meta = load_rows(a.data, a.sample, a.seed, a.lang_field, a.task_field)
    except DataError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    use_lid = not a.no_lid
    if use_lid:
        print(f"language ID on {len(rows):,} rows ...", file=sys.stderr)
        try:
            L.detect(rows, L.GlotLID(a.lid_model))
        except RuntimeError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2

    first = Path(a.data[0].removeprefix("hf:"))
    name = first.name if first.suffix not in (".jsonl", ".json", ".parquet") else f"{first.parent.name}/{first.name}"
    out = a.out or Path(f"datacheck-{(first.stem if first.suffix else first.name).replace('/', '_')}")
    out.mkdir(parents=True, exist_ok=True)

    contamination = None
    if a.eval_repo:
        text_file = out / "_text_for_contamination.jsonl"
        with text_file.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"messages": [{"role": "user", "content": r.prompt},
                                                 {"role": "assistant", "content": r.answer}]}, ensure_ascii=False) + "\n")
        print("contamination screen (afirka-llm-eval; this can take a while) ...", file=sys.stderr)
        contamination = C.run_contamination(a.eval_repo.expanduser().resolve(), text_file.resolve(),
                                            (out / "contamination.json").resolve(), target["languages"],
                                            target.get("contamination_benchmarks", []))
        text_file.unlink(missing_ok=True)

    findings, extra = C.run_checks(rows, target, use_lid, contamination)
    verdict = C.overall(findings)
    meta.update(dataset=" ".join(a.data) if len(a.data) > 1 else name, version=git_version(),
                when=dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
                lid=("GlotLID (cis-lmu/glotlid) on the prompt and answer text" if use_lid
                     else "off: languages are the dataset's own labels, which are not checked"))
    grid = next(f.data["grid"] for f in findings if f.key == "grid")

    (out / "report.md").write_text(markdown(findings, verdict, meta, grid, target), encoding="utf-8")
    (out / "report.json").write_text(json.dumps(
        {"overall": verdict, "target": target["name"], "meta": meta, "findings": C.to_json(findings)},
        indent=2, ensure_ascii=False), encoding="utf-8")
    with (out / "rows.jsonl").open("w", encoding="utf-8") as f:
        for r, pl in zip(rows, extra["placed"]):
            rec = {"row": r.idx, "source": r.source, "lang_label": r.lang_label, **asdict(pl),
                   "task_label": r.task_labels[0] if r.task_labels else None}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    header = f"SFT dataset check: {meta['dataset']} ({meta['checked']:,} rows), target {target['name']}"
    print(console(findings, verdict, header, str(out / "report.md")))
    fail = verdict == C.FAIL or (a.strict and verdict == C.WARN)
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())

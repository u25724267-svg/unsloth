"""Write the findings as a short console summary and a Markdown report."""

from __future__ import annotations

from .checks import FAIL, OK, WARN, Finding

VERDICT = {
    FAIL: "This dataset does not cover what the eval measures. Fix the FAIL items before training on it "
          "for this target.",
    WARN: "The dataset covers the target, with gaps worth a look (WARN items).",
    OK: "The dataset covers every language and task type in the target.",
}


def console(findings: list[Finding], overall: str, header: str, report_path: str, max_details: int = 3) -> str:
    out = [header, ""]
    for f in findings:
        out.append(f"{f.title.upper()[:26]:<27}{f.status:<8}{f.headline}")
        if f.status in (FAIL, WARN):
            out += [f"    {line}" for line in f.details[:max_details]]
    out += ["", f"Overall: {overall}. {VERDICT.get(overall, '')}", f"Full report: {report_path}"]
    return "\n".join(out)


def markdown(findings: list[Finding], overall: str, meta: dict, grid: dict, target: dict) -> str:
    tasks = target["tasks"]
    langs = target["languages"]
    lines = [
        f"# SFT dataset check: {meta['dataset']}",
        "",
        f"**Target:** `{target['name']}`: {' '.join(target.get('description', '').split())}  ",
        f"**Checked:** {meta['checked']:,} rows"
        + (f" (a random sample of {meta['records']:,})" if meta["sampled"] else "")
        + (f"; {meta['unreadable']:,} records had no readable text and were skipped" if meta["unreadable"] else "")
        + f"  \n**Language ID:** {meta['lid']}  \n**Run:** {meta['when']}, sft_datacheck {meta['version']}",
        "",
        f"## Overall: {overall}",
        "",
        VERDICT.get(overall, ""),
        "",
        "| check | result | in one line |",
        "|---|---|---|",
    ]
    lines += [f"| {f.title} | **{f.status}** | {f.headline} |" for f in findings]
    for f in findings:
        lines += ["", f"## {f.title}: {f.status}", "", f.headline + "."]
        if f.details:
            lines.append("")
            lines += [f"- {d}" for d in f.details]
        if f.key == "labels" and f.data.get("examples"):
            lines += ["", "Examples:", "", "| row | label | text looks | source | prompt | answer |", "|---|---|---|---|---|---|"]
            for e in f.data["examples"]:
                cell = lambda s: (s or "").replace("|", "\\|")
                lines.append(f"| {e['row']} | {e['label']} | {e['looks']} | {cell(e['source'])} | "
                             f"{cell(e['prompt'])} | {cell(e['answer'])} |")
        if f.action:
            lines += ["", f"**What to do:** {f.action.strip()}"]

    # grid
    cats = list(tasks)
    min_rows = target["thresholds"]["cell_min_rows"]
    lines += ["", "## Rows per language and task type", "",
              f"Target languages first. A dash is no rows; *italics* is fewer than {min_rows}.", "",
              "| language | " + " | ".join(tasks[c]["label"] for c in cats) + " | other | total |",
              "|---|" + "---:|" * (len(cats) + 2)]
    others = sorted((lg for lg in grid if lg not in langs), key=lambda lg: -sum(grid[lg].values()))
    for lg in [*langs, *others]:
        row = grid.get(lg, {})
        cell = lambda k: "-" if not k else (f"*{k:,}*" if k < min_rows else f"{k:,}")
        tag = lg if lg in langs else f"{lg} (not in target)"
        lines.append(f"| {tag} | " + " | ".join(cell(row.get(c, 0)) for c in cats)
                     + f" | {row.get('other', 0):,} | {sum(row.values()):,} |")

    lines += ["", "## How to read this", "",
              "- **FAIL**: the dataset misses something the target needs; **WARN**: covered, but thin or "
              "lopsided; **OK**: fine; **SKIPPED**: the check could not run (the reason is given).",
              "- A row's **language** comes from its own language field when it has one, otherwise from language "
              "ID on the text. Language ID also checks the labels (see *Language labels match the text*).",
              "- A row's **task type** comes from its task field when that names a task clearly (ner, sentiment, "
              "translation, ...). Vague labels (instruction, multitask) and unlabelled rows are placed by "
              "simple rules on the prompt and answer text, so treat those counts as estimates.",
              "- The target (languages, task types, thresholds) is in "
              f"`sft_datacheck/targets/{target['name']}.yaml`.",
              "- `rows.jsonl` next to this report has every row's language, task type and flags, to filter or fix "
              "the data.",
              "- Coverage is not quality: a dataset can pass every check and still be noisy. This report says "
              "whether the data aims at the right languages and skills, not whether it is good data."]
    return "\n".join(lines) + "\n"

"""Turn per-row placements into the report's findings: one status and plain sentences per check."""

from __future__ import annotations

import json
import subprocess
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import langs as L
from . import tasks as T

OK, WARN, FAIL, SKIP = "OK", "WARN", "FAIL", "SKIPPED"
MIN_LETTERS_FOR_VERDICT = 20      # less identified text than this: no opinion on a row's language
ORDER = {FAIL: 0, WARN: 1, OK: 2, SKIP: 3}


@dataclass
class Finding:
    key: str
    title: str
    status: str
    headline: str
    details: list[str] = field(default_factory=list)
    action: str = ""
    data: dict = field(default_factory=dict)


def pct(a: float, b: float) -> str:
    if not b:
        return "0%"
    v = 100 * a / b
    if 0 < v < 0.1:
        return "<0.1%"
    return f"{v:.0f}%" if v >= 10 or v == 0 else f"{v:.1f}%"


def short(text: str, n: int = 90) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def names(codes) -> str:
    return ", ".join(f"{c} ({L.name(c)})" for c in codes)


# ---------------------------------------------------------------- per-row analysis

@dataclass
class Placed:
    lang: str            # language the row counts toward
    lang_from: str       # "label" | "text" | "none"
    cat: str
    sub: str
    how: str
    direction: str       # en>X, X>en, X>Y, unknown, or "" for non-translation rows
    mismatch: str        # "" | "wrong" | "close"
    detected: str | None


def analyse_row(row, use_lid: bool) -> tuple[Placed, list[str]]:
    cat, sub, how, unknown = T.place(row)
    label = L.normalise(row.lang_label)
    det_all = row.det_prompt + row.det_answer
    detected = L.primary(det_all, exclude=("und", "eng")) or (L.primary(det_all) if use_lid else None)

    direction, lid_pair, from_direction = "", None, None
    if cat == "translation":
        pair = T.parse_direction(row.direction_label)
        lid_pair = T.detect_direction(row.det_prompt, row.det_answer) if use_lid else None
        if lid_pair:
            detected = lid_pair[1]          # the answer side: what the row actually teaches
        pair = pair or lid_pair
        direction = T.direction_kind(*(pair or (None, None)))
        if pair:                            # the non-English side
            from_direction = pair[1] if pair[1] != "eng" else pair[0]

    mismatch = ""
    if use_lid and label and label != "eng":
        mismatch = label_mismatch(label, det_all, row.det_answer, lid_pair, cat == "translation")
    if label:
        lang, lang_from = label, "label"
    elif row.direction_label and from_direction:
        lang, lang_from = from_direction, "label"
    elif from_direction or detected:
        lang, lang_from = from_direction or detected, "text"
    else:
        lang, lang_from = "und", "none"
    return Placed(lang, lang_from, cat, sub, how, direction, mismatch, detected), unknown


def label_mismatch(label: str, det_all: Counter, det_answer: Counter, pair, is_translation: bool) -> str:
    """'' (fine or too little text to tell), 'close', 'english' or 'wrong' for one labelled row."""
    if is_translation:
        # judge only when the answer has enough confidently identified text
        if not pair or sum(w for c, w in det_answer.items() if c != "und") < MIN_LETTERS_FOR_VERDICT:
            return ""
        src, tgt = pair
        if label in (src, tgt):
            return ""
        if L.close(label, src) or L.close(label, tgt):
            return "close"
        return "english" if tgt == "eng" else "wrong"
    known = {c: w for c, w in det_all.items() if c != "und"}
    total = sum(known.values())
    if total < MIN_LETTERS_FOR_VERDICT:
        return ""
    non_eng = {c: w for c, w in known.items() if c != "eng"}
    if sum(non_eng.values()) < 0.2 * total:          # (almost) everything reads as English
        return "english"
    if known.get(label, 0) >= 0.25 * sum(non_eng.values()):
        return ""
    top = max(non_eng, key=non_eng.get)
    return "close" if L.close(label, top) else "wrong"


# ---------------------------------------------------------------- checks

def run_checks(rows, target: dict, use_lid: bool, contamination: dict | None = None) -> tuple[list[Finding], dict]:
    th = target["thresholds"]
    tlangs: list[str] = target["languages"]
    ok_langs = set(tlangs) | set(target.get("also_ok", []))
    tasks_cfg: dict = target["tasks"]
    n = len(rows)

    placed: list[Placed] = []
    unknown_labels: Counter = Counter()
    for r in rows:
        p, unk = analyse_row(r, use_lid)
        placed.append(p)
        unknown_labels.update(unk)

    lang_n = Counter(p.lang for p in placed)
    cat_n = Counter(p.cat for p in placed)
    grid = defaultdict(Counter)
    for p in placed:
        grid[p.lang][p.cat] += 1
    how_n = Counter(p.how for p in placed)
    lang_from = Counter(p.lang_from for p in placed)
    findings: list[Finding] = []

    # 1 languages ---------------------------------------------------------------------------
    missing = [c for c in tlangs if lang_n[c] < th["language_min_rows"]]
    thin = [c for c in tlangs if c not in missing and lang_n[c] < th["language_min_share"] * n]
    have = len(tlangs) - len(missing)
    off = Counter({c: k for c, k in lang_n.items() if c not in ok_langs})
    d = []
    if missing:
        d.append("missing: " + ", ".join(f"{c} ({L.name(c)}{', ' + str(lang_n[c]) + ' rows' if lang_n[c] else ''})"
                                         for c in missing))
    if thin:
        d.append("too little: " + ", ".join(f"{c} {pct(lang_n[c], n)}" for c in thin))
    d.append("covered: " + ", ".join(f"{c} {pct(lang_n[c], n)}" for c in sorted(tlangs, key=lambda c: -lang_n[c])
                                     if c not in missing and c not in thin))
    if off:
        d.append(f"{pct(sum(off.values()), n)} of rows are in languages the eval does not score: "
                 + ", ".join(f"{c} {pct(k, n)}" for c, k in off.most_common(6)))
    src = "the dataset's language labels" if lang_from["label"] >= lang_from["text"] else "language ID on the text"
    d.append(f"language taken from {src} ({pct(lang_from['label'], n)} labelled, "
             f"{pct(lang_from['text'], n)} detected, {pct(lang_from['none'], n)} unknown)")
    findings.append(Finding(
        "languages", "Languages", FAIL if missing else WARN if thin else OK,
        f"{have} of {len(tlangs)} target languages have data",
        d, (f"Add data in {names(missing)}." if missing else "")
        + (f" Add more {', '.join(thin)} (each target language should be at least "
           f"{th['language_min_share']:.0%} of rows)." if thin else ""),
        {"rows": dict(lang_n), "missing": missing, "thin": thin}))

    # 2 task types ------------------------------------------------------------------------
    cats = list(tasks_cfg)
    t_missing = [c for c in cats if cat_n[c] < th["task_min_rows"]]
    t_thin = [c for c in cats if c not in t_missing and cat_n[c] < th["task_min_share"] * n]
    label = lambda c: tasks_cfg[c]["label"]
    d = []
    if t_missing:
        d.append("missing: " + "; ".join(f"{label(c)}{' (' + str(cat_n[c]) + ' rows)' if cat_n[c] else ''} "
                                         f"- the eval tests this with {tasks_cfg[c]['eval']}" for c in t_missing))
    if t_thin:
        d.append("too little: " + ", ".join(f"{label(c)} {pct(cat_n[c], n)}" for c in t_thin))
    d.append("covered: " + ", ".join(f"{label(c)} {pct(cat_n[c], n)}" for c in sorted(cats, key=lambda c: -cat_n[c])
                                     if c not in t_missing and c not in t_thin))
    other_sub = Counter(p.sub for p in placed if p.cat == T.OTHER)
    if cat_n[T.OTHER]:
        d.append(f"{pct(cat_n[T.OTHER], n)} of rows train things the eval does not score: "
                 + ", ".join(f"{s or 'other'} {pct(k, n)}" for s, k in other_sub.most_common()))
    d.append(f"task type taken from the dataset's task labels for {pct(how_n['label'], n)} of rows, "
             f"guessed from the text for {pct(how_n['text'], n)}, not placed for {pct(how_n['unplaced'], n)}")
    if unknown_labels:
        d.append("task labels not recognised (rows were placed from their text): "
                 + ", ".join(f"'{k}' ({v})" for k, v in unknown_labels.most_common(6)))
    findings.append(Finding(
        "tasks", "Task types", FAIL if t_missing else WARN if t_thin else OK,
        f"{len(cats) - len(t_missing)} of {len(cats)} eval task types have data",
        d, (f"Add {', '.join(label(c).lower() for c in t_missing)} data, or accept that SFT will not move "
            "those scores." if t_missing else ""),
        {"rows": dict(cat_n), "missing": t_missing, "thin": t_thin, "how": dict(how_n),
         "other": dict(other_sub), "unknown_labels": dict(unknown_labels)}))

    # 3 language x task grid --------------------------------------------------------------
    present = [c for c in tlangs if c not in missing]
    cells = len(tlangs) * len(cats)
    good = sum(1 for lg in tlangs for c in cats if grid[lg][c] >= th["cell_min_rows"])
    d = []
    for lg in present:
        gaps = [label(c).lower() for c in cats if grid[lg][c] < th["cell_min_rows"] and c not in t_missing]
        if gaps:
            d.append(f"{lg}: little or no {', '.join(gaps)}")
    if not d and present:
        d.append("every covered language has every covered task type")
    findings.append(Finding(
        "grid", "Language x task", OK if good == cells else WARN,
        f"{good} of {cells} language-task combinations have at least {th['cell_min_rows']} rows",
        d, "Fill the gaps listed (missing languages and task types are listed above)." if d and good < cells else "",
        {"grid": {lg: dict(grid[lg]) for lg in grid}, "min_rows": th["cell_min_rows"]}))

    # 4 translation direction -------------------------------------------------------------
    tr = [p for p in placed if p.cat == "translation"]
    if not tr:
        findings.append(Finding("translation", "Translation direction", SKIP, "no translation rows"))
    else:
        dirs = Counter(p.direction for p in tr)
        per = defaultdict(Counter)
        for p in tr:
            per[p.lang][p.direction] += 1
        lopsided = []
        for lg in tlangs:
            a, b = per[lg]["en>X"], per[lg]["X>en"]
            if a + b and min(a, b) < th["translation_min_direction_share"] * (a + b):
                lopsided.append(f"{lg} {a} English->{lg}, {b} {lg}->English")
        d = [f"English->language {pct(dirs['en>X'], len(tr))}, language->English {pct(dirs['X>en'], len(tr))}, "
             f"between two non-English languages {pct(dirs['X>Y'], len(tr))}, unknown {pct(dirs['unknown'], len(tr))}"]
        if lopsided:
            d.append("one direction is under " + f"{th['translation_min_direction_share']:.0%}: " + "; ".join(lopsided))
        if dirs["X>Y"]:
            d.append(f"{dirs['X>Y']} rows translate between two non-English languages; the eval only scores "
                     "translation to and from English")
        if dirs["unknown"] > 0.5 * len(tr):
            d.append("direction unknown for most rows: add a `direction` field (e.g. eng-zul) or run with language ID")
        status = WARN if lopsided or dirs["X>Y"] > 0.2 * len(tr) else OK
        major = "English->language" if dirs["en>X"] >= dirs["X>en"] else "language->English"
        head = (f"{pct(max(dirs['en>X'], dirs['X>en']), len(tr))} of translation rows are {major}; "
                "the eval scores both directions")
        findings.append(Finding("translation", "Translation direction", status, head, d,
                                "Add rows in the thin direction for the languages listed." if lopsided else "",
                                {"directions": dict(dirs), "per_language": {k: dict(v) for k, v in per.items()}}))

    # 5 language labels vs text -----------------------------------------------------------
    labelled = [(r, p) for r, p in zip(rows, placed) if p.lang_from == "label"]
    title = "Language labels"
    if not use_lid:
        findings.append(Finding("labels", title, SKIP, "language ID was turned off (--no-lid)"))
    elif not labelled:
        findings.append(Finding("labels", title, SKIP, "the dataset has no language labels to check"))
    else:
        kinds = Counter(p.mismatch for _, p in labelled)
        m = len(labelled)
        wrong, eng, close_n = kinds["wrong"], kinds["english"], kinds["close"]
        flagged = [(r, p) for r, p in labelled if p.mismatch in ("wrong", "english")]
        d = [f"{pct(wrong, m)} of labelled rows ({wrong:,}) are in a different non-English language than the label",
             f"{pct(eng, m)} ({eng:,}) read as English although labelled as another language "
             "(English content, English-heavy code-mixing, or an English answer)"]
        by_wrong = Counter((p.lang, p.detected) for _, p in flagged if p.mismatch == "wrong")
        by_eng = Counter((p.lang, r.source) for r, p in flagged if p.mismatch == "english")
        if by_wrong:
            d.append("different language, most common: "
                     + ", ".join(f"labelled {a}, text looks {b} ({k:,})" for (a, b), k in by_wrong.most_common(5)))
        if by_eng:
            d.append("reads as English, most common: "
                     + ", ".join(f"{a}{' from ' + s_ if s_ else ''} ({k:,})" for (a, s_), k in by_eng.most_common(5)))
        if close_n:
            d.append(f"another {close_n:,} rows look like a close relative of the labelled language "
                     "(often just short text; not counted)")
        examples = []
        for kind, groups in (("wrong", by_wrong), ("english", by_eng)):
            for key, _ in groups.most_common(3):
                r, p = next((r, p) for r, p in flagged if p.mismatch == kind and
                            ((p.lang, p.detected) if kind == "wrong" else (p.lang, r.source)) == key)
                examples.append({"row": r.idx, "label": p.lang, "looks": p.detected or "eng", "source": r.source,
                                 "prompt": short(r.prompt, 160), "answer": short(r.answer, 120)})
        status = (FAIL if wrong >= th["label_mismatch_fail"] * m else
                  WARN if wrong >= th["label_mismatch_warn"] * m or eng >= th["label_english_warn"] * m else OK)
        head = (f"{pct(wrong, m)} of rows are in a different language than their label, "
                f"{pct(eng, m)} read as English")
        findings.append(Finding(
            "labels", title, status, head, d,
            "Open rows.jsonl (mismatch = wrong or english), look at a few, and fix the labels or drop the rows. "
            "English-looking rows may be fine (e.g. code-mixed social media) but they do not teach the labelled "
            "language." if status != OK else "",
            {"wrong": wrong, "english": eng, "close": close_n, "labelled": m,
             "by_pair": {f"{a}>{b}": k for (a, b), k in by_wrong.items()}, "examples": examples}))

    # 6 does the data teach what the eval asks for ----------------------------------------
    d, weak, fit_data = [], [], {}
    for c, cfg in tasks_cfg.items():
        fit = cfg.get("fit")
        rows_c = [(r, p) for r, p in zip(rows, placed) if p.cat == c]
        if not fit or not rows_c or c in t_missing:     # too few rows for the format to mean anything
            continue
        kind = fit["kind"]
        if kind == "mcq_share":
            got = sum(1 for _, p in rows_c if p.sub == "mcq") / len(rows_c)
            line = f"{label(c)}: {pct(got * len(rows_c), len(rows_c))} of rows are multiple-choice"
        elif kind == "final_number_share":
            got = sum(1 for r, _ in rows_c if T.ends_in_number(r.answer)) / len(rows_c)
            line = f"{label(c)}: {pct(got * len(rows_c), len(rows_c))} of answers end in the final number"
        elif kind == "subkind_share":
            subs = Counter(p.sub for _, p in rows_c)
            got = sum(subs[s] for s in fit["subkinds"]) / len(rows_c)
            line = (f"{label(c)}: " + ", ".join(f"{s} {pct(k, len(rows_c))}" for s, k in subs.most_common()))
        elif kind == "label_overlap":
            want = set(fit["labels"]) - set(fit.get("ignore", []))
            used = Counter(lab for r, _ in rows_c for lab in T.answer_labels(r.answer))
            got = sum(1 for r, _ in rows_c if T.answer_labels(r.answer) & want) / len(rows_c)
            seen = sorted(set(used) & set(fit["labels"]))
            line = (f"{label(c)}: answers use " + (", ".join(f"{k}" for k, _ in used.most_common(6)) or "no type names")
                    + f"; {len(seen)} of the {len(fit['labels'])} eval types appear")
        else:
            continue
        fit_data[c] = round(got, 3)
        if got < fit["min"]:
            weak.append(label(c).lower())
            line += f" - the eval expects {fit['expects']}"
        d.append(line)
    if not d:
        findings.append(Finding("fit", "Answer format", SKIP, "no rows in task types with a format check"))
    else:
        findings.append(Finding(
            "fit", "Answer format", WARN if weak else OK,
            (f"{len(weak)} task type(s) train a different output than the eval scores: {', '.join(weak)}"
             if weak else "answer formats match what the eval scores"),
            d, "Add rows in the eval's format for the task types listed (a mix of formats is fine)." if weak else "",
            {"share_in_eval_format": fit_data}))

    # 7 contamination ---------------------------------------------------------------------
    findings.append(contamination_finding(contamination, th, tlangs))

    summary = {"rows": n, "languages": dict(lang_n), "tasks": dict(cat_n)}
    return findings, {"summary": summary, "placed": placed}


# ---------------------------------------------------------------- contamination (afirka-llm-eval)

def run_contamination(eval_repo: Path, data_file: Path, out: Path, langs: list[str], benchmarks: list[str]) -> dict:
    py = eval_repo / ".venv" / "bin" / "python"
    cmd = [str(py if py.exists() else "python"), "-m", "eval.contamination", "--train-data", str(data_file),
           "--benchmarks", *benchmarks, "--languages", *langs, "--out", str(out)]
    proc = subprocess.run(cmd, cwd=eval_repo, capture_output=True, text=True)
    if proc.returncode != 0 or not out.exists():
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
        return {"error": " / ".join(tail) or f"exit code {proc.returncode}", "command": " ".join(cmd)}
    rep = json.loads(out.read_text(encoding="utf-8"))
    rep["command"] = " ".join(cmd)
    rep["skipped"] = [ln.strip() for ln in proc.stderr.splitlines() if ": skipped (" in ln]
    return rep


def contamination_finding(rep: dict | None, th: dict, tlangs: list[str]) -> Finding:
    title = "Eval test data in training data"
    if rep is None:
        return Finding("contamination", title, SKIP, "not run (add --eval-repo PATH to afirka-llm-eval)")
    if "error" in rep:
        return Finding("contamination", title, SKIP, "the screen could not run: " + rep["error"],
                       data={"command": rep.get("command")})
    hits = []
    for bench, per in rep["results"].items():
        for lg, v in per.items():
            if v["flagged"]:
                hits.append((v["pct"], bench, lg, v["flagged"], v["n"]))
    hits.sort(reverse=True)
    worst = hits[0][0] if hits else 0.0
    status = FAIL if worst >= th["contamination_fail_pct"] else WARN if worst >= th["contamination_warn_pct"] else OK
    d = [f"{b} {lg}: {f} of {k} test items ({p}%)" for p, b, lg, f, k in hits[:8]]
    if rep.get("skipped"):
        d.append(f"not screened ({len(rep['skipped'])} benchmark-language pairs could not be loaded): "
                 + "; ".join(rep["skipped"][:4]) + (" ..." if len(rep["skipped"]) > 4 else ""))
    d.append("screening only (verbatim 13-word overlap): finding nothing does not prove the data is clean")
    head = (f"test items of {len({(b) for p, b, *_ in hits if p >= th['contamination_warn_pct']})} benchmark(s) "
            "appear in the training data" if status != OK else "no eval test items found in the training data")
    return Finding("contamination", title, status, head, d,
                   "Remove the matching rows (the eval repo's contamination.json lists examples) before training; "
                   "scores on those benchmarks are not trustworthy otherwise." if status != OK else "",
                   {"worst_pct": worst, "hits": [dict(zip(("pct", "benchmark", "lang", "flagged", "n"), h)) for h in hits]})


def overall(findings: list[Finding]) -> str:
    worst = min((f.status for f in findings if f.status != SKIP), key=ORDER.get, default=OK)
    return worst


def to_json(findings: list[Finding]) -> list[dict]:
    return [asdict(f) for f in findings]

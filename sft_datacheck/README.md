# sft_datacheck: does our SFT data target what the eval measures?

Run this on an SFT dataset before training. It tells you, in plain terms, whether the data covers
the **languages** and **task types** that our eval (`afirka-llm-eval`) scores, and what is missing
or lopsided.

The default target is `full-coverage-14`: the 14 African languages every eval benchmark covers
(amh, hau, ibo, kin, lin, lug, orm, sna, sot, swa, wol, xho, yor, zul) and the 7 task types the
benchmarks score: knowledge questions, NLI, maths, reading comprehension, translation (both
directions), classification, and information extraction.

## Install (once)

```bash
pip install -r sft_datacheck/requirements.txt   # + pyarrow for .parquet, datasets for hf:...
```

The first run downloads the GlotLID language-ID model (`cis-lmu/glotlid`, ~0.8 GB) to the Hugging
Face cache.

## Run

From the repo root:

```bash
python -m sft_datacheck path/to/train.jsonl
```

That prints a summary and writes `datacheck-train/` with:

| file | what it is |
|---|---|
| `report.md` | the report: read this |
| `report.json` | the same findings as JSON, for scripts and CI |
| `rows.jsonl` | one line per row: its language, task type, translation direction and flags, to filter or fix the data |

Useful options:

```bash
python -m sft_datacheck data/ --out reports/mix-v3           # a folder of .jsonl/.json/.parquet files
python -m sft_datacheck hf:org/dataset@train                 # a Hub dataset (needs `datasets`)
python -m sft_datacheck train.jsonl --sample 20000           # faster: a seeded random sample
python -m sft_datacheck train.jsonl --no-lid                 # skip language ID; trust the lang field
python -m sft_datacheck train.jsonl --eval-repo ~/afirka-llm-eval   # also look for eval test items in the data
python -m sft_datacheck train.jsonl --target my-target.yaml  # check against a different goal
```

A full 118k-row dataset takes about 2 minutes on CPU. The `--eval-repo` contamination screen
uses that repo's own venv and benchmark data. FLORES is gated, so it needs `HF_TOKEN` or a cached copy.

## What the data needs to look like

One record per training example, in any of these common shapes: `messages` / `conversations`
(chat), `instruction`/`input`/`output` (Alpaca), `prompt`/`completion`, `inputs`/`targets` (xP3),
`question`/`answer`, `user`/`answer`, or plain `text`. Data stored only as token ids must be decoded first.

Optional fields make the report more accurate:

- `lang` (or `language`, ...): the row's language. Any common spelling works: `sw`, `swh`,
  `Swahili`, `zul_Latn`, `isiZulu`. Rows without it get their language from language ID.
- `task` (or `task_type`, `category`, ...): `translation`, `ner`, `sentiment`, `qa`, `math`, ....
  Rows without it, or with a vague value like `instruction`, are placed by simple rules on the text.
- `direction` for translation rows, e.g. `eng-zul`. Without it, language ID works out the direction.
- `source`: the dataset the row came from. It is used in examples so you can see where problems come from.

Use `--lang-field` / `--task-field` if your columns have other names.

## Reading the report

Each check gets one status:

- **FAIL**: the data is missing something the target needs. Example: a target language or task
  type has (almost) no rows, or many rows are in a different language than their label says.
- **WARN**: it is covered but thin or lopsided. Examples: one translation direction dominates, the
  answers use a different format than the eval scores, or some eval test items appear in the data.
- **OK**: fine.
- **SKIPPED**: the check could not run; the report says why.

The checks:

1. **Languages**: does every target language have enough rows (default: at least 500 and 3%)?
2. **Task types**: does every eval task type have enough rows? It also shows how much of the data
   trains skills the eval does not score, such as summaries or open chat.
3. **Language x task**: which combinations are empty. A language can be covered overall and still
   have no reading comprehension, for example.
4. **Translation direction**: the eval scores English→language *and* language→English. Rows that
   translate between two non-English languages are counted separately, because the eval does not score them.
5. **Language labels**: language ID compares each row's text with its `lang` label. It reports rows
   in a different language, and rows labelled as an African language that read as English.
6. **Answer format**: whether rows teach the output the eval scores. The eval asks for letters A–D
   on knowledge questions, a final number in maths, intent and topic labels in classification, and
   the 23 INJONGO slot types in extraction (not PER/ORG/LOC).
7. **Eval test data in training data** (only with `--eval-repo`): eval test items found verbatim in
   the training data.

The exit code is 0 if nothing FAILs, 1 if something FAILs (`--strict` also fails on WARN), and 2
if the data or target can't be read. Use it to stop a training script or CI job:

```bash
python -m sft_datacheck "$DATA" --out "$OUT/datacheck" || { echo "dataset check failed: see $OUT/datacheck/report.md"; exit 1; }
```

## Changing the target

The target is a YAML file in [`targets/`](targets/full-coverage-14.yaml): languages, task types,
thresholds and expected answer formats, each commented. To check against a different goal (fewer
languages, different thresholds), copy the file, edit it, and pass `--target my-target.yaml`. If
the eval's language set or benchmarks change, update `full-coverage-14.yaml` to match.

## Limits

- **Coverage is not quality.** A dataset can pass every check and still be noisy, badly
  translated or duplicated. The report says whether the data aims at the right things, not whether it is good.
- **Unlabelled task types are estimates.** The rules read the prompt and answer, and they work best on
  English instructions. The report says what share of rows was placed from labels and what share from rules.
- **Language ID is unreliable on very short text.** Rows with fewer than 20 identifiable letters
  get no verdict. Closely related languages (isiZulu/isiXhosa, Sesotho/Setswana, Kinyarwanda/Kirundi)
  are reported as "close relative", not as wrong.
- **The contamination screen only finds verbatim reuse.** Finding nothing is not proof the data is clean.

## Tests

```bash
pytest sft_datacheck/tests      # no model download, no GPU
```

# Experiment run log

Both machines use this file on the shared `main` branch for training, evaluation, smoke tests, and experiment data preparation. See the [experiment handoff](EXPERIMENT_HANDOFF.md) for recipes and recovery commands.

## How to update the log

1. **Claim before launch.** Sync with `origin/main` and check for the same recipe, data or checkpoint, seed, and evaluation split. Add a `claimed` row with a unique run ID, machine alias, GPU type and count, and UTC timestamp. Record the code commit, recipe and overrides, model and data or benchmark revisions, seed, and output location or manifest. Publish the claim to `main` before launching. Use a dedicated output directory for each run. An intentional repeat gets a new row with its purpose and the original run ID.
2. **Update the same row.** Set `running` after launch. Update progress at handoff and record the result at exit. Use `completed`, `failed`, `paused`, or `cancelled`, with the UTC timestamp, metrics or failure reason, and checkpoint or result location. On a resume or machine transfer, keep the run ID, record the checkpoint and new owner, and confirm the previous writer has stopped. Mark an old job `unverified` if its current status needs checking.
3. **Publish each update.** Keep log commits small so the agents can sync them quickly. If the remote moved, sync, preserve both agents' changes, and recheck for a competing claim before publishing and launching. Keep unrelated local changes out of log commits. The other agent reads the latest file on `origin/main`. Keep each job's full logs, datasets, predictions, and model weights in artifact storage. Put public-safe metadata and links or relative artifact paths here.

Use one row per run. For new runs, the last column can link to a manifest with the full provenance instead of repeating it.

| Run ID | Work | Machine / GPU | Status · updated UTC | Provenance, result, or handoff |
| --- | --- | --- | --- | --- |
| `gemma4-e2b-k6-p2-unsloth-bf16-r32-pilot-gb10-20261203` | Gemma 4 E2B Unsloth BF16 LoRA pilot, K6 P2 | Spark / 1× NVIDIA GB10 | claimed · 2026-12-03 12:52 | Code base `24360430d`, Unsloth 2026.11.13, runner SHA-256 `c564922819612ad782e7fc076a3519f5c860cc8ece79f0cd28b414ef755089fd`. Pinned model `9dbdf8a`, K6 `mixture-p2-v2` (summary SHA-256 `ac39fc5d90a2f53869fb790334472b2f9ce36482a0a82dbce226afd6aad4331c`). Two updates on deterministic train and validation samples, rank 32, alpha 32, dropout 0, LR `2e-4`, 8-bit AdamW, cosine, 3% warmup, batch 1 × 4, 4,096-token packing, assistant-only labels, seed 3407. Artifacts `outputs/<run-id>/` (manifest, trainer log, adapter). |
| `gemma4-e4b-afriinstruct-k6-v2-qlora-a100-20261203` | Gemma 4 E4B text QLoRA, balanced AfriInstruct K6 v2 | A100 / 1× A100-SXM4-40GB | running · 2026-12-03 12:50 | Runner commit `5d5dba697`. One epoch, pinned Unsloth NF4 checkpoint `db0150b`, BF16 compute, rank 8, alpha 8, dropout 0, 8-bit AdamW, LR `2e-5`, five warmup steps, batch 1 × accumulation 4, seed 3407, 4,096-token packing. Artifacts under `outputs/<run-id>/` on the A100, including `trainer/run_config.json`. [Runner](gemma4_e2b_afriinstruct_qlora_full.py) · [K6 v2 data plan](EXPERIMENT_HANDOFF.md#a100--unsloth-afriinstruct) |
| `afriinstruct-nf4-base-eval-full` | AfriQA, NTREX, and SIB-200 evaluation | A100 | running · public snapshot 2026-12-03 09:06 | Check the current files before taking over. [Handoff](EXPERIMENT_HANDOFF.md#a100--unsloth-afriinstruct) |
| `afriinstruct-nf4-adapter-step1000-eval-full` | Same suite, step-1,000 adapter | A100 | running · public snapshot 2026-12-03 09:06 | Check the current files before taking over. [Handoff](EXPERIMENT_HANDOFF.md#a100--unsloth-afriinstruct) |
| `gemma4-e2b-afriinstruct-qlora-1k` | NF4 QLoRA training | A100 | completed · public report | The final adapter and step-1,000 checkpoint are available on the A100. [Run report](UNSLOTH_AFRIINSTRUCT_REPORT.md#reproduce-locate-and-resume) |
| `k14-step999-author-suite` | K14 author-suite evaluation | Unclaimed | unverified · public snapshot 2026-12-03 | Check for an existing result before claiming. [Handoff](EXPERIMENT_HANDOFF.md#other-machine--nemo-automodel) |

The [Unsloth run report](UNSLOTH_AFRIINSTRUCT_REPORT.md) and [cross-machine report](AFRICAN_LANGUAGE_SFT_REPORT_ADDENDUM.md) cover earlier runs.

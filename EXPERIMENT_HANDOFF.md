# African-language SFT experiment handoff

Snapshot from the A100 workspace on 2026-12-03 (UTC).

Use the [shared experiment run log](EXPERIMENT_RUN_LOG.md) on `main` for current status, claims, and results.

## Sync the code and pick up work

- Use the shared Unsloth `main` branch on both machines. Use short-lived branches when an experiment needs code or recipe changes. For GPU jobs, record the Git commit and use one owner and one output directory per run, for example `outputs/<experiment>-<host>-<run-id>/`.
- The A100 checkout was at Unsloth `1d98612c3b4e7e3ed93629ac2e839cc65997e55b` on `main`. The evaluator expects a sibling checkout named `Automodel`. Its scorer and seven benchmark files were verified against the local run manifests at AutoModel `4734ed78fff4df0cdd1dfd93a42f9dd0128be663`. Use that commit or match the manifest hashes. Keep any existing work in the receiving checkout.
- **Suggested split.** The A100 finishes the active Unsloth AfriInstruct evaluation. The other machine checks for an existing K14 author-suite run or result, then takes the K14 evaluation if it is still open and has the checkpoint. Record the claim in the shared run log.

## A100 · Unsloth AfriInstruct

| Work | Status and evidence |
|---|---|
| Full dataset transfer | Complete. The A100 verified all 419 files. The 4,096-token data view contains 8,706,695 training and 87,625 validation records. [Data readiness](unsloth_setup_files/afriinstruct_full_studio_4096/READINESS.md) |
| Gemma 4 E2B Dynamic 4-bit QLoRA | Complete at 1,000 updates. One A100-SXM4-40GB, 16,145,419 input tokens, 1h 9m 26s trainer runtime, 9.03 GiB peak allocated GPU memory. Development loss fell from 5.3755 to 2.7554. The final adapter and resumable checkpoint are in `outputs/gemma4-e2b-afriinstruct-qlora-1k/{final_adapter,checkpoint-1000}/`. |
| Base vs. step-1,000 adapter on AfriQA, NTREX, and SIB-200 | Both 42-record pilots scored. At about 09:06 UTC, the full prediction files were still growing and had 3,596 base rows and 4,626 adapter rows out of 4,946 per arm. Full metrics were pending. Check the current files before taking over either arm. |
| BF16 LoRA reference | Two-update smoke passed. The 1,000-update attempt stopped before the first update on an SDPA backward attention-bias alignment error. Matched BF16 runs and the BF16/NF4 comparison are open. [Run report](UNSLOTH_AFRIINSTRUCT_REPORT.md) · [Comparison plan](FINETUNING_EXPERIMENT_PLAN.md) |
| Balanced AfriInstruct K6 pilot data | Prepared `outputs/afriinstruct-balanced-k6-v2/` with 16,225 training rows and 900 development rows across Hausa, Igbo, Kinyarwanda, Swahili, Yoruba, and isiZulu. Covers translation, NER, and POS. Translation is balanced in both directions and POS falls short of the target in all six languages. The directory contains `prepare.py`, both Parquets, `audit.json` with split hashes, and coverage CSVs. Training on this mixture is unverified. |

The full generation run writes to `outputs/afriinstruct-eval/full/`. Inspect `base.log`, `adapter.log`, the two JSONL files, and `status.json` once the launcher exits. The adapter log showed CUDA allocator warnings while predictions continued to arrive. Completion requires a successful score for each arm with 4,946 unique benchmark IDs and zero missing records.

If the A100 needs to resume generation, wait until the prior writer has exited. Use the same `generate --arm … --output …` invocation from the local `full/run.sh` for the affected arm, preserving its JSONL and matching `.manifest.json`. The evaluator skips completed IDs and checks the manifest before appending. Generation needs one visible BF16-capable GPU and both pinned Hugging Face snapshots cached for offline use. Keep a single writer per JSONL. [Evaluator](gemma4_e2b_afriinstruct_eval.py)

To score complete prediction files from the Unsloth root, use the AutoModel environment with the benchmark dependencies installed. Scoring runs on CPU.

```bash
run_dir=outputs/afriinstruct-eval/full
score_python=../Automodel/.venv/bin/python
"$score_python" -B gemma4_e2b_afriinstruct_eval.py score \
  --predictions "$run_dir/base.jsonl" --output "$run_dir/base.metrics.json" &&
"$score_python" -B gemma4_e2b_afriinstruct_eval.py score \
  --predictions "$run_dir/adapter.jsonl" --output "$run_dir/adapter.metrics.json"
```

The within-run comparison is the pinned Unsloth NF4 base versus that same base plus the adapter. A separate historical NeMo run scored its own base and step-999 adapter on the same suite. Timing and score differences across those jobs have several contributing variables, including training exposure, adapter settings, and hardware. [Historical NeMo benchmark report](../Automodel/examples/vlm_finetune/gemma4/AFRIINSTRUCT_LORA_FULL_BENCHMARK_REPORT.md)

## Other machine · NeMo AutoModel

1. **Verify K14 first.** The original rank-32 K14 P3 run completed 1,000 updates. Look for `/home/casper/checkpoints/gemma4-e2b-k14/p3-r32-1k-v1/epoch_0_step_999/` on the source host or its staged copy. Verify `model/adapter_model.safetensors` has SHA-256 `da196a1ef094f1708f6a8d2254ac12b0449f9c969e5d3c74ba74320df5fe085f`. Check the other machine's result directories or job queue for K14 before launching. [Checkpoint inventory and copy commands](../Automodel/examples/vlm_finetune/gemma4/KSERIES_NEXT_RUN_HANDOFF.md)
2. **Run K14's author suite if still open.** Reuse the base/K6/K10 benchmark environment and provenance. Match all 160 configurations across AfriMMLU, AfriXNLI, AfriMGSM CoT, and Belebele, eight languages, and five prompts. Keep zero-shot settings and no example limit for the full run. The committed base, K6, and K10 bundles are under `Automodel/kseries-benchmark/results/author-suite/`. [K10 run provenance](../Automodel/kseries-benchmark/results/author-suite/k10-step999-20260815/run_provenance.json) · [Reference launcher](../Automodel/kseries-benchmark/results/run-control/k10-author-suite-20260815.sh)
3. **Check the other open checkpoints.** The last available record for nested K10 P2 50M verified launch through four updates. Look for `/checkpoints/gemma4-e2b-k10/p2-nested-50m-r16-2ep-nvidia-lr-v1` and final step 3,373. AfriGemma E2B Top-40 Gold reached update 7,000 before a worker termination. Its transfer manifest lists `epoch_3_step_6499` as the latest archived checkpoint and `epoch_2_step_5999` as the lowest-validation-loss checkpoint. Verify availability before planning a resume or evaluation. [Nested K10 plan](../Automodel/examples/vlm_finetune/gemma4/K10_P2_NESTED_50M_DATA_PREREGISTRATION.md) · [Top-40 transfer manifest](../Automodel/data/afrigemma-sft-top40-gold/documentation/afrigemma-transfer-manifest.json)

From the AutoModel checkout, inside the matching benchmark environment, set `K14_CHECKPOINT` to the verified step directory. Run this dry run into a new directory and confirm `task_count: 160` in the provenance. Then use a separate output directory for the full run and omit `--dry-run`.

```bash
python tools/run_author_benchmarks.py \
  --suite all --checkpoint-path "${K14_CHECKPOINT:?Set K14_CHECKPOINT}" \
  --output-dir "kseries-benchmark/results/dry-run/k14-step999-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ)" \
  --dry-run
```

The original Spark inventory, six completed later NeMo runs, and the existing base/K6/K10 scores are summarized in the [cross-machine report addendum](AFRICAN_LANGUAGE_SFT_REPORT_ADDENDUM.md).

## Copying artifacts and reporting back

- A Git sync brings the tracked scripts and reports. The `outputs/` tree is ignored, so use shared storage or a direct copy for the artifacts a job needs. For K14, copy the NeMo checkpoint if it is missing. The Unsloth adapter and Parquets are only needed for work that uses those artifacts.
- If moving the Unsloth evaluation, copy the relevant prediction JSONL files with their matching manifests after the source writers stop. For the adapter arm also copy the complete `final_adapter/` directory (about 77 MiB). Its `adapter_model.safetensors` SHA-256 is `8532876f3a3b5ff5ebef82ba407f81dfad87f2adb7d44b9a3cb2aeba5140cd1f`. For a balanced-pilot data transfer, copy the entire `afriinstruct-balanced-k6-v2/` directory (about 3.4 MiB) and verify its Parquets against `audit.json`.
- Report back with the run ID, owner hostname/GPU, Git SHA, checkpoint and data or task hashes, status, and output location. Include metrics, provenance, sample logs or prediction files, and any failure or resume point.

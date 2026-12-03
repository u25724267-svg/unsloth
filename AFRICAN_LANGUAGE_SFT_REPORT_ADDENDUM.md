# African-language SFT experiments — cross-machine addendum

December 2, 2026

This updates the Spark reporting brief with evidence from the A100 workspace and the adjacent NeMo AutoModel checkout. The six original Spark experiments remain the historical inventory. The full AfriInstruct archive is now confirmed on the A100 destination, the Gemma base-model author-suite control is complete, and the available records establish seven additional completed training runs across A100 and `pitori`.

## AfriInstruct on the A100

- **Archive received and reused.** The A100 workspace contains the extracted `e2b-full-v1` archive. All 419 files passed SHA-256 verification against the transfer manifest. A shared 4,096-token data view retained **8,706,695 training records** and **87,625 validation records**, with Parquet files for Unsloth and matching NeMo manifests. [Checksums](unsloth_setup_files/e2b-full-v1.SHA256SUMS) · [Data readiness report](unsloth_setup_files/afriinstruct_full_studio_4096/READINESS.md)
- **Studio and BF16 qualification.** A 64-record training smoke test with a 1,000-record evaluation file verified the Studio conversation schema. Training moved to scripts after the full Parquet file exceeded the configured upload limit. The BF16 LoRA script passed a two-update smoke test. Its 1,000-update attempt stopped before the first update when PyTorch SDPA backward rejected a misaligned attention bias. The matched BF16 framework comparison remains open. [Unsloth run report](UNSLOTH_AFRIINSTRUCT_REPORT.md#unsloth-bf16-reference-attempt)
- **Dynamic 4-bit QLoRA completed.** After a 60-update smoke test and an eight-update packing qualification, a fresh rank-8, alpha-8 adapter trained for **1,000 updates** on one **A100-SXM4-40GB**. The run used a pinned Unsloth NF4 base, BF16 compute, assistant-response loss, and 4,096-token packing. It prepared a seeded pool of 220,000 conversations and consumed 4,000 of its 7,059 packs. The final adapter and resumable step-1,000 checkpoint are present on the VM. [Run configuration](outputs/gemma4-e2b-afriinstruct-qlora-1k/run_config.json) · [Final adapter](outputs/gemma4-e2b-afriinstruct-qlora-1k/final_adapter) · [Checkpoint](outputs/gemma4-e2b-afriinstruct-qlora-1k/checkpoint-1000)

| Completed QLoRA run metric | Result |
|---|---:|
| Non-padding training input tokens | 16,145,419 |
| Trainer runtime, including validation and checkpoint work | 1 h 9 min 26 s |
| Peak allocated GPU memory | 9.03 GiB |
| Development loss on 1,000 records, step 0 → step 1,000 | 5.3755 → 2.7554 |

The loss trend measures fit on the frozen development sample. Held-out generation results for the final adapter remain pending. A framework speedup or quantization effect requires matched hardware, model, data, adapter settings, token exposure, and validation workloads. [Training metrics](outputs/gemma4-e2b-afriinstruct-qlora-1k/train_results.json) · [Trainer state](outputs/gemma4-e2b-afriinstruct-qlora-1k/trainer_state.json) · [Comparison protocol](FINETUNING_EXPERIMENT_PLAN.md)

## Additional NeMo K-series training on `pitori`

The mixture registry documents six more independent Gemma 4 E2B LoRA runs from the pinned base. P2 and P3 reuse their earlier mixtures over two epochs. P4 uses five million prepared tokens per language per epoch, so total exposure grows with language count. Checkpoint steps use NeMo's zero-based indexing. [Two-epoch run report](../Automodel/examples/vlm_finetune/gemma4/KSERIES_TWO_EPOCH_RUN_REPORT.md) · [Completed-run registry](../Automodel/examples/vlm_finetune/gemma4/DATA_MIXTURE_REGISTRY.md#completed-runs)

| Completed two-epoch run | LoRA rank | Updates | Prepared token exposure | Final checkpoint step |
|---|---:|---:|---:|---:|
| K6 P2, NVIDIA learning-rate schedule | 16 | 2,116 | 62,697,980 | 2,115 |
| K10 P2, original learning-rate schedule | 32 | 2,116 | 62,698,624 | 2,115 |
| K10 P2, NVIDIA learning-rate schedule | 16 | 2,116 | 62,698,624 | 2,115 |
| K14 P3, NVIDIA learning-rate schedule | 16 | 2,110 | 62,707,124 | 2,109 |
| K10 P4, fixed tokens per language | 16 | 3,362 | 100,000,000 | 3,361 |
| K14 P4, fixed tokens per language | 16 | 4,708 | 140,000,000 | 4,707 |

On the same K10 validation set, the rank-16 P2 and P4 runs finished at losses of **2.1900** and **2.2969**, respectively. P4 also changed language balance, task balance, and sources, so the comparison leaves the effect of token budget unresolved. A nested K10 P2 50M mixture was prepared, and its training launch was verified through the first four updates. Its final checkpoint and downstream results remain unverified in the available records. [K10 composition analysis](../Automodel/examples/vlm_finetune/gemma4/K10_30M_VS_50M_DATA_COMPOSITION_REPORT.md) · [Nested 50M run record](../Automodel/examples/vlm_finetune/gemma4/K10_P2_NESTED_50M_DATA_PREREGISTRATION.md#active-c2-run)

## Base, K6, and K10 author-suite results

The base Gemma 4 E2B control completed all **160** configurations. The three raw bundles share the same base revision, upstream harness revision, task hashes, sample counts, prompt variants, and zero-shot settings, with no example limit. The base and adapter runs record different AutoModel commits. The table gives each benchmark's unweighted mean across eight languages, including English, and five prompt variants. K6 and K10 refer to the original rank-32, 1,000-update adapters at step 999. [Base results](../Automodel/kseries-benchmark/results/author-suite/base-20260818/google__gemma-4-E2B-it/results_2026-08-19T06-16-42.281084.json) · [K6 results](../Automodel/kseries-benchmark/results/author-suite/k6-step999-20260814/__workspace__checkpoints__k6__epoch_0_step_999__model/results_2026-08-15T14-45-32.801757.json) · [K10 results](../Automodel/kseries-benchmark/results/author-suite/k10-step999-20260815/__workspace__checkpoints__k10__epoch_0_step_999__model/results_2026-08-16T16-50-49.101813.json)

| Benchmark and metric | Base | K6 | K10 |
|---|---:|---:|---:|
| AfriMMLU accuracy | 27.25% | 30.71% | 29.74% |
| AfriXNLI accuracy | 39.75% | 40.78% | 42.51% |
| AfriMGSM CoT exact match, flexible extraction | 9.06% | 12.63% | 13.95% |
| Belebele accuracy | 23.78% | 41.04% | 40.67% |

AfriMGSM strict exact match was **0%** for all three models. On flexible extraction, the mean across the seven African-language slices rose from **5.46%** to **6.14%** for K6 and **7.27%** for K10. English accounted for most of the aggregate gain. These descriptive means have no paired uncertainty estimates. K14 author-suite results remain unverified in the available artifacts.

## AfriGemma data and qualification

- **Top-40 Gold.** Prepared **407,567 training records** and **70,053 validation records** after deduplication, length filtering, and benchmark overlap checks. A re-audit found zero matches against the configured blocklist. Exact FLORES+ overlap coverage remains unresolved. The E2B LoRA qualification passed 20 updates and a resume through update 25. The later 10,000-update run reached **7,000** in the progress log before a worker termination. The transfer manifest lists `epoch_3_step_6499` as the latest archived checkpoint and `epoch_2_step_5999` as the lowest-validation-loss checkpoint. [Preparation and audit report](../Automodel/data/afrigemma-sft-top40-gold/documentation/TOP40_GOLD_PREPARATION_REPORT.md) · [Training log](../Automodel/data/afrigemma-sft-top40-gold/documentation/training-logs/resume-from-step-500.log) · [Transfer manifest](../Automodel/data/afrigemma-sft-top40-gold/documentation/afrigemma-transfer-manifest.json)
- **Additional qualification evidence.** The E4B Top-40 Gold LoRA qualification saved a checkpoint after ten updates. The separate, broader E2B inventory recipe prepared **668,189 training records** and **68,834 validation records**. Its two-GPU attempt reached 13 updates before a CUDA out-of-memory error. Both remain qualification evidence. [E4B checkpoint configuration](../Automodel/vlm_checkpoints/gemma4_e4b_top40_gold_peft_qual_2k_20/epoch_0_step_9/config.yaml) · [E2B inventory plan](../Automodel/examples/vlm_finetune/gemma4/AFRIGEMMA_INVENTORY_ORIGINAL_E2B_RUN_PLAN.md) · [E2B training log](../Automodel/training_logs/gemma4-e2b-afrigemma-full-extract.log)

## Remaining work for the consolidated report

1. Publish per-language and per-prompt results with paired uncertainty where predictions allow it. Confirm the selected K14 checkpoints and add matched K14 and later K-series evaluations.
2. Run the untouched Dynamic 4-bit base and the step-1,000 Unsloth adapter on the same 4,946-record AfriQA/NTREX/SIB-200 suite. The matched BF16 runs and a controlled BF16/NF4 comparison are needed for framework and precision claims. [Evaluation and parity plan](FINETUNING_EXPERIMENT_PLAN.md)
3. Confirm the final status and checkpoint availability for nested K10 P2 50M and Top-40 Gold. Consolidate Inkuba evaluation evidence and carry forward the strict NER, instruction-following, and retention gaps in the Spark brief.

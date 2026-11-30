# AfriInstruct fine-tuning with Unsloth

Project record as of November 30, 2026

## Purpose and current status

The project is developing an African-language adaptation pipeline with continued pretraining (CPT) followed by supervised fine-tuning (SFT). The Gemma 4 E2B experiments use an existing AfriInstruct workload to answer two questions before investing in CPT. How much does the training framework change throughput, memory, and GPU-hours at equal work? How much held-out quality can we retain when we train LoRA adapters on a quantized base? The eventual SFT recipe should be selected on the CPT checkpoint using the cost to reach agreed quality targets in the priority languages and tasks. [Experiment plan](FINETUNING_EXPERIMENT_PLAN.md)

| Run | Status | What it established |
| --- | --- | --- |
| NeMo AutoModel Gemma 4 E2B BF16 LoRA | Completed July 2026 on one GB10 | Historical training reference and held-out quality baseline |
| Unsloth Studio | Small data smoke test completed | The AfriInstruct conversation schema worked in Studio |
| Unsloth BF16 LoRA | Two-step smoke passed. The 1,000-step attempt stopped before its first update | The matched framework comparison is still open |
| Unsloth Dynamic 4-bit QLoRA | 60-step smoke, eight-step packed qualification, and 1,000-step run completed on one A100 | Unsloth's published 4-bit recipe is operational on this workload |

The completed Unsloth run processed **16,145,419 non-padding input tokens** in **1h 9m 26s** of trainer runtime with **9.03 GiB peak allocated GPU memory**. Development loss fell from **5.3755** to **2.7554**. Its final adapter and optimizer checkpoint are available locally. The common held-out generation evaluation is pending. [Run metrics](outputs/gemma4-e2b-afriinstruct-qlora-1k/train_results.json) · [Trainer state](outputs/gemma4-e2b-afriinstruct-qlora-1k/trainer_state.json)

## Roots in NeMo AutoModel

The direct predecessor was `gemma4-e2b-afriinstruct-lora-full-1k-v1`. It used `google/gemma-4-E2B-it` at revision `9dbdf8a839e4e9e0eb56ed80cc8886661d3817cf`. Although the data was text-only, E2B is a conditional-generation multimodal model. NeMo used its VLM fine-tuning recipe, froze the vision and audio towers and embeddings, and trained text-side LoRA adapters. [NeMo run report](../Automodel/examples/vlm_finetune/gemma4/AFRIINSTRUCT_LORA_FULL_1K_RUN_REPORT.md) · [NeMo recipe](../Automodel/examples/vlm_finetune/gemma4/gemma4_e2b_afriinstruct_peft.yaml)

| Historical NeMo setting | Value |
| --- | --- |
| Hardware and precision | One NVIDIA GB10 on Spark, BF16 with SDPA |
| LoRA | Rank 16, alpha 32, dropout 0, 26,333,184 trainable parameters |
| Workload | 1,000 optimizer updates, 4,096-token packs, local batch 1, gradient accumulation 8 |
| Optimizer and schedule | AdamW, weight decay `0.01`, 50-step warmup, cosine decay from `2e-4` to `2e-5` |
| Training work | 31,353,533 packed input tokens and 10,260,635 supervised label tokens |
| Throughput and memory | 946.5 median input tokens/s, 30.32 GiB peak training allocation |
| Validation and runtime | Ten passes over 87,640 validation rows. Loss fell from 2.9849 to 2.5322. Validation accounted for 14.94 of 24.23 hours |

The NeMo adapter was also scored on the AfriInstruct paper's benchmark of **4,946 unique prompts** across QA, translation, and topic classification. QA token F1 went from 7.08 to 39.86, translation chrF++ from 25.44 to 30.54, and topic accuracy from 46.40% to 71.85%. These are the historical **NeMo adapter's** results. The benchmark report records the prompt construction, scoring, decoding settings, and known generation issues, including some repetition in translated outputs. [NeMo generation benchmark](../Automodel/examples/vlm_finetune/gemma4/AFRIINSTRUCT_LORA_FULL_BENCHMARK_REPORT.md) · [AfriInstruct paper](https://aclanthology.org/2024.findings-emnlp.793/)

The experiment plan also draws on the separate NeMo **K-series** work. K6 covered Hausa, Igbo, Kinyarwanda, Swahili, Yoruba, and isiZulu and used rank 32, alpha 32, dropout `0.05`, and a peak learning rate of `5e-5`. K6 informed the comparison protocol and priority-language evaluation. The Unsloth runs documented here used the full AfriInstruct training archive as their source. [K-series handoff](../Automodel/examples/vlm_finetune/gemma4/KSERIES_NEXT_RUN_HANDOFF.md) · [K6 evaluation matrix](../Automodel/kseries-benchmark/K6_BENCHMARK_MATRIX.md)

## Data lineage and preparation

1. **Source and original split.** The NeMo preparation job used `llama-lang-adapt/AfriInstruct-Data` at revision `0a6325e6806ffcd7b3baefcc3c6b2de435ac6e1e`. It normalized text and metadata, removed exact prompt/answer duplicates, and used a deterministic hash split with a 1% validation target and seed 42. The resulting `e2b-full-v1` archive contained 288 train shards and 128 validation shards, plus the manifests and summary. xP3 accounted for 92.84% of archived rows, which makes per-language and per-task evaluation important. [Original data preparation and composition](../Automodel/examples/vlm_finetune/gemma4/AFRIINSTRUCT_LORA_FULL_1K_RUN_REPORT.md)
2. **Transfer.** The original archive came from Spark through the Cloud Storage fallback. The local archive preserves relative shard paths, metadata, and manifests. The 419-file SHA-256 manifest was checked at extraction. [Transfer handoff](AFRIINSTRUCT_SPARK_TRANSFER_HANDOFF.md) · [File checksums](unsloth_setup_files/e2b-full-v1.SHA256SUMS)
3. **Shared 4,096-token view.** The local data preparation produced Parquet for Unsloth and matching meta manifests for NeMo. They preserve the same retained rows and metadata. The Parquet schema contains `messages` with a `user` turn followed by an `assistant` turn, plus `lang`, `task`, `source`, and `_text_tokens`. Rows over the context budget were excluded from this view. [Data readiness report](unsloth_setup_files/afriinstruct_full_studio_4096/READINESS.md) · [Parquet audit and hashes](unsloth_setup_files/afriinstruct_full_studio_4096/audit.json)

| Split | Original NeMo archive | Shared 4,096-token view | Removed |
| --- | ---: | ---: | ---: |
| Train | 8,708,033 | 8,706,695 | 1,338 |
| Validation | 87,640 | 87,625 | 15 |

We first exercised Studio with a 64-row training file and a 1,000-row evaluation file. The full training Parquet was about 1.2 GB and exceeded the 500 MB upload limit encountered in Studio. We moved training to local Python scripts, where the dataset paths, hyperparameters, logs, and checkpoints can be reproduced from the shell. [Studio training sample](afriinstruct_studio_smoke_64.jsonl) · [Studio evaluation sample](afriinstruct_studio_eval_1000.jsonl) · [Studio BF16 preset](gemma4_e2b_afriinstruct_lora_baseline.yaml)

## Unsloth BF16 reference attempt

The BF16 script adapted Unsloth's Gemma E2B text example to use the historical Google revision, the local 4,096-token splits, SDPA, rank 16 and alpha 32, and 26,333,184 trainable parameters. It targeted 276 text projections, including Gemma's per-layer projections. It kept the historical effective batch of eight, AdamW, the 50-step warmup, cosine decay, and the 100-step checkpoint cadence. The script uses Unsloth's packing and assistant-response masking. [BF16 reference script](gemma4_e2b_afriinstruct_baseline.py)

Two issues surfaced during bring-up:

- The Gemma template helper added a beginning-of-sequence token beyond the template used in the shared Parquet audit. One retained row grew from 4,096 to 4,097 tokens. The BF16 script was updated to use the exact audited template for tokenization and export. The length check and a two-step A100 test passed with per-block compilation disabled.
- The 1,000-step BF16 attempt later failed before step one. The terminal traceback showed PyTorch's efficient SDPA backward rejecting a misaligned attention bias with `RuntimeError: attn_bias is not correctly aligned (strideH)`. The output directory contains the resolved run configuration. It has no saved optimizer checkpoint or final adapter. A full-data BF16 qualification of the attention path is still required. [Failed run configuration](outputs/gemma4-e2b-afriinstruct-lora-full-1k/baseline.json)

## Unsloth Dynamic 4-bit QLoRA

This run tested Unsloth's published training stack with its notebook starter settings. The pinned checkpoint is `unsloth/gemma-4-E2B-it-unsloth-bnb-4bit` at `0ae102ac289cc3f17500a607ad817849778b8ba7`. It uses bitsandbytes NF4 and double quantization for selected frozen weights, BF16 compute, and higher precision for the modules in its skip list. The official E2B text notebook supplies rank **8**, alpha **8**, dropout **0**, `adamw_8bit`, an effective batch of **4**, and seed **3407**. We enabled 4-bit loading and trained fresh adapters. [Official E2B text script](https://github.com/unslothai/notebooks/blob/main/python_scripts/Gemma4_%28E2B%29-Text.py) · [Pinned quantization config](https://huggingface.co/unsloth/gemma-4-E2B-it-unsloth-bnb-4bit/resolve/0ae102ac289cc3f17500a607ad817849778b8ba7/config.json)

### Smoke test and packed qualification

- **60-step smoke.** We drew 3,000 training and 1,000 validation conversations from the respective archive-derived splits, with language/task coverage prioritized. Every selected conversation fit in 1,024 tokens with one BOS token, and there was no exact conversation overlap between the samples. The run used `2e-4`, five warmup steps, and unpacked batches. It completed with mean training loss 2.297 and development loss 3.163. The adapter reloaded and generated three held-out translations. The Swahili, Yoruba, and Hausa greedy samples all showed repetition. [Smoke script](gemma4_e2b_afriinstruct_qlora_smoke.py) · [Sampling audit](unsloth_setup_files/afriinstruct_qlora_smoke_1024/audit.json) · [Generated answers](outputs/gemma4-e2b-afriinstruct-qlora-smoke/generation_samples.json)
- **Eight-step packed qualification.** We enabled 4,096-token packing on the prepared training pool, checked assistant labels within individual packed segments, ran eight updates, evaluated 64 development examples, and saved a complete checkpoint. The run peaked at 9.03 GiB allocated. The Unsloth packer produced 7,059 batches from the prepared pool. [Qualification log](outputs/gemma4-e2b-afriinstruct-qlora-1k-qualification.log) · [Qualification metrics](outputs/gemma4-e2b-afriinstruct-qlora-1k-qualification/train_results.json)

### Completed 1,000-step recipe

The script drew **220,000 conversations** without replacement from across the 8,706,695-row training split using seed 3407. It rendered the non-thinking `gemma-4` template with exactly one BOS token and retokenized with the pinned Dynamic 4-bit tokenizer. All selected rows fit the length cap. After shuffling and packing, the 1,000 updates used **4,000 of 7,059 packs**, about 0.567 epochs of the prepared packed pool. The 1,000-row development split was frozen from the QLoRA smoke sample. [Full-run script](gemma4_e2b_afriinstruct_qlora_full.py) · [Training pool audit](unsloth_setup_files/afriinstruct_qlora_full_4096/audit.json) · [Resolved training arguments](outputs/gemma4-e2b-afriinstruct-qlora-1k/run_config.json)

| Setting | Value |
| --- | --- |
| Precision and scope | Dynamic NF4 frozen base, BF16 compute, text attention and MLP LoRA, frozen vision and audio |
| Adapter | Rank 8, alpha 8, dropout 0, no trained bias, 12,079,104 trainable parameters |
| Batching | 4,096-token best-fit decreasing packing, batch 1 × accumulation 4, unpacked validation batch 4 |
| Template and labels | Non-thinking `gemma-4` with one BOS token per conversation, assistant-response loss |
| Optimization | `adamw_8bit`, `2e-5` peak learning rate, linear decay, 50 warmup steps, weight decay `0.001` |
| Evaluation and checkpoints | Development loss at step 0 and every 100 steps. Save every 100 steps and retain the three latest checkpoints |
| Runtime | One A100-SXM4-40GB, Unsloth `2026.11.6`, Transformers `5.5.4`, PyTorch `2.13.0+cu130`. Per-block compilation disabled |

### Results and interpretation

| Metric | Result |
| --- | ---: |
| Optimizer steps | 1,000 of 1,000 |
| Mean training loss | 3.1932 |
| Development loss at steps 0 / 100 / 500 / 1,000 | 5.3755 / 3.3312 / 2.8155 / 2.7554 |
| Non-padding training input tokens | 16,145,419 |
| Trainer runtime, including validation and checkpoint work | 4,165.8 seconds |
| Peak allocated / reserved CUDA memory | 9.03 / 9.17 GiB |

Development loss improved at every recorded evaluation, with most of the improvement early in the run. This measures next-token loss on the frozen, in-distribution development sample. The full adapter's translation, QA, classification, generation termination, and retention scores remain open. [Run log](outputs/gemma4-e2b-afriinstruct-qlora-1k.log) · [Training metrics](outputs/gemma4-e2b-afriinstruct-qlora-1k/train_results.json) · [Evaluation history](outputs/gemma4-e2b-afriinstruct-qlora-1k/trainer_state.json)

The historical NeMo and completed Unsloth results describe different end-to-end jobs. They used a GB10 and an A100 respectively, processed 31.35M and 16.15M input tokens, and used different checkpoints, adapter ranks, optimizers, packing, and validation workloads. A framework speedup or a quantization quality estimate requires the matched runs in the experiment plan. [Parity and timing protocol](FINETUNING_EXPERIMENT_PLAN.md)

## Reproduce, locate, and resume

Run commands from the Unsloth checkout on the VM. The examples use the installed Studio Python environment. The pinned Dynamic 4-bit weights must be cached for offline execution. The prepared training and validation directories already exist on this VM. On a fresh copy, run the QLoRA smoke script with `prepare` if its JSONL samples are missing, then run the full script with `prepare`. To generate a fresh training pool alongside the existing one, supply `--data-dir` during both preparation and training. [Smoke and preparation script](gemma4_e2b_afriinstruct_qlora_smoke.py) · [Full-run entry point](gemma4_e2b_afriinstruct_qlora_full.py)

```bash
# Start inside the repository. Run the training command inside this session.
tmux new -s afriinstruct-qlora
```

```bash
set -o pipefail
mkdir -p outputs
CUDA_VISIBLE_DEVICES=1 UNSLOTH_BLOCK_COMPILE=0 HF_HUB_OFFLINE=1 \
  "$HOME/.unsloth/studio/unsloth_studio/bin/python" -u \
  gemma4_e2b_afriinstruct_qlora_full.py train \
  --output-dir outputs/gemma4-e2b-afriinstruct-qlora-1k-replay \
  2>&1 | tee -a outputs/gemma4-e2b-afriinstruct-qlora-1k-replay.log
```

Select the available GPU for the new process. Detach from `tmux` with `Ctrl+B`, then `D`. Reattach with `tmux attach -t afriinstruct-qlora`. For an interrupted run, use the same output directory and prepared data, and append `--resume-from-checkpoint <path-to-latest-complete-checkpoint>` to the training command before the pipe. The script accepts checkpoints from unfinished runs with the same step budget. Starting a new experiment from the completed adapter or training past step 1,000 requires a new recipe. [Resume implementation](gemma4_e2b_afriinstruct_qlora_full.py)

| Artifact | Where to find it |
| --- | --- |
| Final QLoRA adapter | [Final adapter directory](outputs/gemma4-e2b-afriinstruct-qlora-1k/final_adapter), including [adapter weights](outputs/gemma4-e2b-afriinstruct-qlora-1k/final_adapter/adapter_model.safetensors) and [adapter config](outputs/gemma4-e2b-afriinstruct-qlora-1k/final_adapter/adapter_config.json) |
| Complete training state | [Step-1,000 checkpoint](outputs/gemma4-e2b-afriinstruct-qlora-1k/checkpoint-1000) with adapter, optimizer, scheduler, RNG, and Trainer state. Steps 800 and 900 are also retained |
| Provenance and logs | [Run arguments](outputs/gemma4-e2b-afriinstruct-qlora-1k/run_config.json), [data audit](unsloth_setup_files/afriinstruct_qlora_full_4096/audit.json), and [complete console log](outputs/gemma4-e2b-afriinstruct-qlora-1k.log) |

For inference, load the adapter together with its pinned Dynamic 4-bit base. The final adapter weights are about 47 MiB and contain only the LoRA update. The `outputs/` paths above refer to artifacts on this VM and are Git-ignored. Preserve the local artifacts when moving the run to a different machine. [Base model and revision](https://huggingface.co/unsloth/gemma-4-E2B-it-unsloth-bnb-4bit/tree/0ae102ac289cc3f17500a607ad817849778b8ba7)

## Remaining experiments

1. **Measure the completed adapter's held-out quality.** Run the untouched Dynamic 4-bit checkpoint and the step-1,000 adapter on identical prompts with the same template, decoding, and stop rules. Reuse the historical 4,946-prompt AfriInstruct suite and scorer. Report QA token F1, translation chrF++ by direction, topic accuracy and macro-F1, and generation failures such as repetition, wrong-language replies, and length-limit hits. Keep the smoke-test development split for model selection and the paper suite for held-out reporting. [Benchmark script](../Automodel/tools/afriinstruct_benchmark.py) · [Historical evaluation protocol](../Automodel/examples/vlm_finetune/gemma4/AFRIINSTRUCT_LORA_FULL_BENCHMARK_REPORT.md)
2. **Measure the framework and precision effects with matched runs.** Qualify the BF16 packed attention path on the A100 and run NeMo BF16 and Unsloth BF16 on the same inputs, label masks, effective token budget, checkpoint schedule, and hardware. For a controlled precision comparison, use the same base revision, data, optimizer, and adapter targets for BF16 and NF4. Keep the completed Dynamic 4-bit run as the practical Unsloth recipe result. Record input and supervised token throughput, peak memory, evaluation time, and GPU-hours to a predefined quality target. [Matched comparison protocol](FINETUNING_EXPERIMENT_PLAN.md)
3. **Extend to Nemotron and post-CPT SFT.** The plan's next model family is NVIDIA Nemotron Nano 9B v2. Start with an untouched instruction-model evaluation and qualify its training path. For the CPT pilot, start from the chosen pretrained base and use document-disjoint raw text and held-out passages. Compare the original base and the same base after CPT under both the reference SFT recipe and the selected candidate. Quantize the exact post-CPT checkpoint for the candidate 4-bit arm. Judge the result on per-language quality, English retention, and the combined cost of CPT and SFT. [Nemotron and CPT experiment plan](FINETUNING_EXPERIMENT_PLAN.md#nemotron-and-continued-pretraining)

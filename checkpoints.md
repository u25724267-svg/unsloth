# Which checkpoint to use

Use the checkpoint with the lowest recorded validation loss **within the run you want**. Validation sets and recipes vary across runs, so these scores do not rank the models against one another. The links below open the checkpoint folders in Cloud Storage.

| Run | Best checkpoint | Validation loss |
| --- | --- | ---: |
| Gemma 4 12B Unified, Unsloth NF4 QLoRA, K6 P2 v2, one epoch | [checkpoint-1986](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/gemma4-12b-k6-p2-nf4-r8-spark-1epoch-standalone-v1/checkpoint-1986) | 1.1180 |
| Gemma 4 E2B, Unsloth BF16 LoRA, K6 P2 v2, one epoch | [checkpoint-1949](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/gemma4-e2b-k6-p2-unsloth-bf16-r32-1epoch-gb10-20261203/checkpoint-1949) | 1.3327 |
| Gemma 4 E2B, NeMo AutoModel rank-32 LoRA, K6 P2 | [epoch_0_step_999](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/gemma4-e2b-k6-p2-r32-1k-v1/checkpoints/epoch_0_step_999) | 2.5103 |
| Gemma 4 E2B, NeMo AutoModel rank-32 LoRA, K10 P2 | [epoch_0_step_999](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/gemma4-e2b-k10-p2-r32-1k-v1/checkpoints/epoch_0_step_999) | 2.6892 |
| Gemma 4 E2B, NeMo AutoModel rank-32 LoRA, K14 P3 | **[epoch_0_step_899](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/gemma4-e2b-k14-p3-r32-1k-v1/checkpoints/epoch_0_step_899)** | **2.8951** |

For inference with Unsloth, use the exported final adapters. Their weights match the selected checkpoints. [12B final adapter](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/gemma4-12b-k6-p2-nf4-r8-spark-1epoch-standalone-v1/final_adapter) · [E2B final adapter](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/gemma4-e2b-k6-p2-unsloth-bf16-r32-1epoch-gb10-20261203/final_adapter)

For inference with NeMo AutoModel, use the model subfolder inside the selected checkpoint. For resuming training, use a complete checkpoint folder. On K14 P3, step 899 has the lowest validation loss. Step 999 is the latest resume point, with validation loss 2.8963. [K14 latest checkpoint](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/gemma4-e2b-k14-p3-r32-1k-v1/checkpoints/epoch_0_step_999)

The two Unsloth pilots each saved one checkpoint. Use these to reproduce the pilot runs. [12B pilot, checkpoint-24](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/gemma4-12b-k6-p2-nf4-r8-spark-pilot-standalone-v1/checkpoint-24) · [E2B pilot, checkpoint-2](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/gemma4-e2b-k6-p2-unsloth-bf16-r32-pilot-gb10-20261203-r3/checkpoint-2)

The validation scores come from each Unsloth checkpoint's trainer state or each NeMo checkpoint's loss record.

## A100 checkpoints

| Run | Use for inference and evaluation | Validation loss | Resume point |
| --- | --- | --- | --- |
| Gemma 4 E2B AfriInstruct QLoRA | [**Step 1,000 final adapter**](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/gemma4-e2b-afriinstruct-qlora-1k/final_adapter) | 2.755433 | [Step 1,000](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/gemma4-e2b-afriinstruct-qlora-1k/checkpoint-1000) |
| Gemma 4 E4B K6 P2 v2 QLoRA | [**Step 1,900 adapter**](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/gemma4-e4b-k6-p2-v2-qlora-a100-20261203/checkpoint-1900) | 1.308938 | [Step 1,944](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/gemma4-e4b-k6-p2-v2-qlora-a100-20261203/checkpoint-1944) is the end-of-run state. |
| Tiny Aya Base K6 P2 v2 | [**Step 19,044 final adapter**](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/tiny-aya-k6-p2-v2/tiny-aya-base-k6-p2-v2-qlora-a100-20261206/final_adapter) | 1.916955 | [Step 38,088](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/tiny-aya-k6-p2-v2/tiny-aya-base-k6-p2-v2-qlora-a100-20261206/checkpoint-38088) is the last training state before early stopping. |
| Tiny Aya Earth K6 P2 v2 | [**Step 19,044 final adapter**](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/tiny-aya-k6-p2-v2/tiny-aya-earth-k6-p2-v2-qlora-a100-20261206/final_adapter) | 0.907113 | [Step 38,088](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/tiny-aya-k6-p2-v2/tiny-aya-earth-k6-p2-v2-qlora-a100-20261206/checkpoint-38088) is the last training state before early stopping. |

The E4B K6 `final_adapter` contains the step-1,944 weights, which scored 1.308969. Tiny Aya Earth had the lower loss on the shared Tiny Aya validation split. The Tiny Aya adapter configs reference local A100 paths. Use `CohereLabs/tiny-aya-base` at `d62ac17e241c871fc52e9a95d7b0e2615189d7d5` or `CohereLabs/tiny-aya-earth` at `0624fafbe200f930b89566fc4ec4da314ba48d89` with the corresponding adapter.

### Other archived A100 checkpoints

- **Earlier training states.** Gemma E2B steps 800 and 900 scored 2.763327 and 2.757551. Gemma E4B K6 step 1,800 scored 1.310428.
- **Balanced AfriInstruct E4B K6 v2.** [Step 100](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/gemma4-e4b-k6-p2-v2-qlora-a100-20261203/gemma4-e4b-afriinstruct-k6-v2-qlora-a100-20261203/checkpoint-100) is the resume point for this stopped run. Its validation loss was 0.483345 on its own split.
- **Qualification and smoke checks.** Gemma E2B qualification step 8, Gemma E2B smoke step 60, and the two Tiny Aya smoke adapters are for reproducing those checks. [Gemma E4B Top-40 Gold qualification](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/afrigemma-sft-top40-gold/qualifications/gemma4-e4b-top40-gold-peft-qual-2k-20/checkpoints/epoch_0_step_9) saved `epoch_0_step_9` after ten updates with validation loss 2.534349.

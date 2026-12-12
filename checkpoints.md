# Which checkpoint to use

Use the checkpoint with the lowest recorded validation loss **within the run you want**. Validation sets and recipes vary across runs, so these scores do not rank the models against one another. The links below open the checkpoint folders in Cloud Storage.

| Run | Best checkpoint | Validation loss |
| --- | --- | ---: |
| Gemma 4 12B Unified, Unsloth NF4 QLoRA, K6 P2 v2, one epoch | [checkpoint-1986](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/gemma4-12b-k6-p2-nf4-r8-spark-1epoch-standalone-v1/checkpoint-1986) | 1.1180 |
| Gemma 4 E2B, Unsloth BF16 LoRA, K6 P2 v2, one epoch | [checkpoint-1949](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/gemma4-e2b-k6-p2-unsloth-bf16-r32-1epoch-gb10-20261203/checkpoint-1949) | 1.3327 |
| Gemma 4 E2B, NeMo AutoModel rank-32 LoRA, K6 P2 | [epoch_0_step_999](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/gemma4-e2b-k6-p2-r32-1k-v1/checkpoints/epoch_0_step_999) | 2.5103 |
| Gemma 4 E2B, NeMo AutoModel rank-32 LoRA, K10 P2 | [epoch_0_step_999](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/gemma4-e2b-k10-p2-r32-1k-v1/checkpoints/epoch_0_step_999) | 2.6892 |
| Gemma 4 E2B, NeMo AutoModel rank-32 LoRA, K14 P3 | **[epoch_0_step_899](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/gemma4-e2b-k14-p3-r32-1k-v1/checkpoints/epoch_0_step_899)** | **2.8951** |

For inference with Unsloth, use the exported final adapters. Their weights match the selected checkpoints. [12B final adapter](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/gemma4-12b-k6-p2-nf4-r8-spark-1epoch-standalone-v1/final_adapter) Â· [E2B final adapter](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/gemma4-e2b-k6-p2-unsloth-bf16-r32-1epoch-gb10-20261203/final_adapter)

For inference with NeMo AutoModel, use the model subfolder inside the selected checkpoint. For resuming training, use a complete checkpoint folder. On K14 P3, step 899 has the lowest validation loss. Step 999 is the latest resume point, with validation loss 2.8963. [K14 latest checkpoint](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/gemma4-e2b-k14-p3-r32-1k-v1/checkpoints/epoch_0_step_999)

The two Unsloth pilots each saved one checkpoint. Use these to reproduce the pilot runs. [12B pilot, checkpoint-24](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/gemma4-12b-k6-p2-nf4-r8-spark-pilot-standalone-v1/checkpoint-24) Â· [E2B pilot, checkpoint-2](https://console.cloud.google.com/storage/browser/afrigemma-sg/models/gemma4-e2b-k6-p2-unsloth-bf16-r32-pilot-gb10-20261203-r3/checkpoint-2)

The validation scores come from each Unsloth checkpoint's trainer state or each NeMo checkpoint's loss record.
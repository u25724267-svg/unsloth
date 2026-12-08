# Parallel Tiny Aya K6 QLoRA on two A100s

Run Tiny Aya Base on A100 GPU 0 and Earth on A100 GPU 1. Both jobs use identical training settings and the same labeled K6 P2 v2 Parquets. Confirm the physical indices on the GPU host before starting the servers and update the mapping if its A100s use different indices. [Shared recipe](recipe.json)

The recipe follows AfriScience-MT Appendix B.3 with frozen NF4 weights, BF16 compute, rank and alpha 64, seven projection targets, 8-bit AdamW, learning rate `2e-4`, linear decay, five warmup steps, weight decay `0.01`, 2,048 tokens, batch 4 with four accumulation steps, and seed 3407. Train for up to ten epochs with patience two. Alpha follows the paper's `alpha = rank`. Use zero dropout and validate approximately once per epoch. The shared input files contain explicit assistant labels, so Studio's completion masking and packing are off. [AfriScience-MT](https://arxiv.org/html/2605.29741)

## Prepare the shared dataset once

Publish the data-preparation claim in the [experiment log](../../EXPERIMENT_RUN_LOG.md). Run from the repository root in the Unsloth environment. Download both pinned snapshots with an authorized Hugging Face account. The commands print local snapshot paths that the GPU host will use.

```bash
recipe=experiments/tiny_aya_k6/recipe.json
base_snapshot=$(hf download "$(jq -r '.models.base.repo_id' "$recipe")" \
  --revision "$(jq -r '.models.base.revision' "$recipe")")
earth_snapshot=$(hf download "$(jq -r '.models.earth.repo_id' "$recipe")" \
  --revision "$(jq -r '.models.earth.revision' "$recipe")")

python experiments/tiny_aya_k6/prepare.py \
  --source outputs/gemma4-e4b-k6-p2-v2-qlora-a100-20261203/dataset \
  --base-snapshot "$base_snapshot" --earth-snapshot "$earth_snapshot" \
  --output outputs/tiny-aya-k6-p2-v2
```

The preparation script verifies the original K6 Parquet checksums and retains their order and multiplicities. It renders both shared files with Earth's native template, masks prompt tokens, supervises the assistant answer and its terminating tokens, and excludes conversations over 2,048 tokens. Stage byte-identical copies for the two instances below.

## Start one headless API server per GPU

The training API accepts one active LLM job per backend process. Use separate loopback ports and Studio workspaces, each restricted to the UUID of its assigned card. From the repository root, run the block once per variant in separate terminal sessions. Each workspace uses its own Studio authentication. [Training API admission](../../studio/backend/routes/training.py)

Install `wandb` in the Studio Python environment and configure the host's W&B login before starting the workers. The recipe enables metric reporting to `dsfsi/unsloth-sft-runs`. Add the W&B run link to the experiment log after the first training metric appears.

```bash
set -euo pipefail
recipe=experiments/tiny_aya_k6/recipe.json
variant=base                  # base or earth
studio_python=${STUDIO_PYTHON:-"$HOME/.unsloth/studio/unsloth_studio/bin/python"}
instance_root="$PWD/outputs/tiny-aya-k6-studio/$variant"
dataset_dir="$instance_root/assets/datasets/tiny-aya-k6-p2-v2"
gpu_index=$(jq -er --arg v "$variant" '.runs[$v].gpu_index' "$recipe")
port=$(jq -er --arg v "$variant" '.runs[$v].port' "$recipe")
gpu_uuid=$(nvidia-smi -i "$gpu_index" --query-gpu=uuid --format=csv,noheader,nounits)
wandb_entity=$(jq -er '.tracking.entity' "$recipe")
wandb_project=$(jq -er '.tracking.project' "$recipe")

mkdir -p "$dataset_dir"
cp outputs/tiny-aya-k6-p2-v2/{train.parquet,validation.parquet,audit.json} "$dataset_dir/"
env -u WANDB_SERVICE CUDA_VISIBLE_DEVICES="$gpu_uuid" UNSLOTH_STUDIO_HOME="$instance_root" \
  WANDB_ENTITY="$wandb_entity" WANDB_PROJECT="$wandb_project" \
  WANDB_BASE_URL=https://api.wandb.ai WANDB_MODE=online WANDB_LOG_MODEL=false \
  "$studio_python" -B studio/backend/run.py --api-only --host 127.0.0.1 \
    --port "$port" --no-cloudflare
```

## Render and submit the requests

```bash
recipe=experiments/tiny_aya_k6/recipe.json
variant=base                 # base or earth
dataset_dir="$PWD/outputs/tiny-aya-k6-studio/$variant/assets/datasets/tiny-aya-k6-p2-v2"
port=$(jq -er --arg v "$variant" '.runs[$v].port' "$recipe")

repo=$(jq -er --arg v "$variant" '.models[$v].repo_id' "$recipe")
revision=$(jq -er --arg v "$variant" '.models[$v].revision' "$recipe")
snapshot=$(hf download "$repo" --revision "$revision")
run_id=$(jq -er --arg v "$variant" '.runs[$v].id' "$recipe")

(
  cd "$dataset_dir" &&
  jq -r '.splits | to_entries[] | "\(.value.sha256)  \(.key).parquet"' audit.json |
    sha256sum --check
) &&
mkdir -p "outputs/$run_id" &&
jq --arg model "$snapshot" --arg run "$run_id" \
  --slurpfile audit "$dataset_dir/audit.json" '
    .request as $recipe |
    $recipe + {
      model_name: $model,
      project_name: $run,
      start_request_id: $run,
      save_steps: ($audit[0].splits.train.rows /
        ($recipe.batch_size * $recipe.gradient_accumulation_steps) | ceil)
    }
  ' "$recipe" > "outputs/$run_id/request.json"
```

Render a separate two-update smoke request for each model using the first 64 eligible records of the shared train file. Verify GPU assignment, NF4, BF16 compute, the LoRA target count, the assistant labels, and adapter reload on each card.

```bash
jq '
  .project_name += "-smoke" | .start_request_id += "-smoke" |
  .max_steps = 2 | .dataset_slice_start = 0 | .dataset_slice_end = 63 |
  .early_stopping_patience = 0 | .eval_steps = 0 | .save_steps = 0
' "outputs/$run_id/request.json" > "outputs/$run_id/smoke.json"
```

Publish the smoke claims before submitting the two `smoke.json` requests to their respective servers. After qualification, publish both full-run claims and submit the two `request.json` requests. Use the credential for that instance and record each job ID, GPU UUID, and output location in the shared run log. [Training API](../../studio/backend/routes/training.py)

```bash
request_file="outputs/$run_id/smoke.json"  # use request.json for the claimed full run
curl --fail-with-body --silent --show-error \
  --header "Authorization: Bearer ${STUDIO_TOKEN:?}" \
  --header "Content-Type: application/json" \
  --data-binary "@$request_file" \
  "http://127.0.0.1:$port/api/train/start"
```

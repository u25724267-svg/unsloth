#!/usr/bin/env bash
#SBATCH --job-name=k6-gemma4-12b
#SBATCH --partition=gpu
#SBATCH --nodelist=spark-dsfsi
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:gb10:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00

set -euo pipefail
usage() {
    printf 'Usage: sbatch %s {pilot RUN_ID | full RUN_ID [checkpoint-N] | evaluate RUN_ID TRAIN_RUN_ID}\n' "$0" >&2
    exit 2
}

(( $# >= 2 && $# <= 3 )) || usage
mode=$1
run_id=$2
extra=
if (( $# == 3 )); then extra=$3; fi
id_pattern='^[a-zA-Z0-9][a-zA-Z0-9._-]*$'
[[ "$run_id" =~ $id_pattern ]] || usage

case "$mode" in
    pilot) (( $# == 2 )) || usage ;;
    full) [[ -z "$extra" || "$extra" =~ ^checkpoint-[0-9]+$ ]] || usage ;;
    evaluate) [[ "$extra" =~ $id_pattern ]] || usage ;;
    *) usage ;;
esac
if [[ -z "${SLURM_JOB_ID:-}" ]] || [[ "$(hostname -s)" != spark-dsfsi ]]; then
    printf 'This launcher requires a Slurm allocation on spark-dsfsi.\n' >&2
    exit 2
fi

cd /home/casper/unsloth
repo=$PWD
revision=55cdba0740a9765956f49501f689a66b098feda3
image_tag=unsloth-k6-gb10:20261113
expected_image=sha256:aff23cc9660de3110346db372f7209a15a3aae0b9381964dae5d21df3a8820cb
model="$repo/Data/models/gemma-4-12b-it/$revision"
data="$repo/Data/gemma4-k6"
dest="$repo/outputs/$run_id"
runner="$repo/scripts/gemma4_12b_k6.py"
if [[ ! -s "$model/verified-model.json" || ! -s "$model/model.safetensors" ]]; then
    printf 'The pinned checkpoint has not finished downloading and verification.\n' >&2
    exit 2
fi
for path in "$data/mixture-p2-v2/train_meta.json" "$data/mixture-p2-v2/validation_meta.json" "$runner" "$repo/.env"; do
    if [[ ! -r "$path" ]]; then
        printf 'Required input is unreadable: %s\n' "$path" >&2
        exit 2
    fi
done
image=$(docker image inspect "$image_tag" --format '{{.Id}}')
if [[ "$image" != "$expected_image" ]]; then
    printf 'Unexpected image for %s: %s\n' "$image_tag" "$image" >&2
    exit 2
fi

python_args=()
mounts=()
if [[ "$mode" == full && -n "$extra" ]]; then
    if [[ ! -s "$dest/$extra/trainer_state.json" || ! -s "$dest/$extra/optimizer.pt" || ! -s "$dest/wandb-id.txt" ]]; then
        printf 'Cannot resume: missing checkpoint state or W&B run ID for %s.\n' "$run_id" >&2
        exit 2
    fi
    python_args+=(--resume "/work/$extra")
else
    if [[ "$mode" == evaluate ]]; then
        adapter="$repo/outputs/$extra/final_adapter"
        if [[ ! -s "$adapter/adapter_model.safetensors" || ! -s "$adapter/adapter_config.json" ]]; then
            printf 'No final adapter found for %s.\n' "$extra" >&2
            exit 2
        fi
        mounts+=(--mount "type=bind,source=$adapter,target=/adapter,readonly")
        python_args+=(--adapter /adapter)
    fi
    mkdir "$dest"
fi

exec 9>"$dest/.slurm.lock"
flock -n 9
mkdir -p "$dest/wandb"
job="$SLURM_JOB_ID"
install -m 644 "$runner" "$dest/runner-$job.py"
install -m 644 "$repo/scripts/k6_12b_spark.sbatch" "$dest/slurm-$job.sbatch"
printf '%s\n' "$image" > "$dest/runtime-image.txt"
git rev-parse HEAD > "$dest/code-revision.txt"

printf 'Job %s on %s. Run %s (%s).\n' "$job" "$(hostname -s)" "$run_id" "$mode"
if docker run --rm --name "k6-12b-slurm-$job" --gpus device=0 --ipc=host \
    --user "$(id -u):$(id -g)" \
    --mount "type=bind,source=$dest,target=/work" \
    --mount "type=bind,source=$dest/wandb,target=/logs/wandb" \
    --mount "type=bind,source=$data,target=/data,readonly" \
    --mount "type=bind,source=$model,target=/model,readonly" \
    --mount "type=bind,source=$repo/.env,target=/run/secrets/experiment.env,readonly" \
    "${mounts[@]}" \
    -e HOME=/work -e USER=casper -e LOGNAME=casper -e HF_HUB_OFFLINE=1 -e HF_HOME=/work/huggingface \
    -e TORCHINDUCTOR_CACHE_DIR=/work/inductor -e TRITON_CACHE_DIR=/work/triton \
    -e "K6_CODE_REVISION=$(cat "$dest/code-revision.txt")" -e SLURM_JOB_ID \
    --workdir /work --entrypoint /opt/venv/bin/python "$image" \
    -u "/work/runner-$job.py" "$mode" --run-id "$run_id" "${python_args[@]}" \
    2>&1 | tee "$dest/console-$job.log"; then
    rc=0
else
    rc=$?
fi
printf '%s\n' "$rc" > "$dest/exit-code-$job"
exit "$rc"

#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf 'Usage: bash %s {pilot|full} RUN_ID\n' "$0" >&2
    exit 2
}

(( $# == 2 )) || usage
mode=$1
run_id=$2
[[ "$mode" == pilot || "$mode" == full ]] || usage
[[ "$run_id" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]] || usage
[[ "$(hostname -s)" == spark-dsfsi ]] || { printf 'This launcher uses the Spark’s local model and dataset.\n' >&2; exit 2; }

cd "$(dirname "$(realpath "$0")")/.."
repo=$PWD
revision=55cdba0740a9765956f49501f689a66b098feda3
image=sha256:aff23cc9660de3110346db372f7209a15a3aae0b9381964dae5d21df3a8820cb
model="$repo/Data/models/gemma-4-12b-it/$revision"
data="$repo/Data/gemma4-k6"
dest="$repo/outputs/$run_id"
runner="$repo/scripts/gemma4_12b_k6.py"

test -s "$model/verified-model.json"
test -s "$model/model.safetensors"
test -r "$data/mixture-p2-v2/train_meta.json"
test -r "$data/mixture-p2-v2/validation_meta.json"
test -r "$repo/.env"
docker image inspect "$image" >/dev/null

mkdir -p "$repo/outputs/.k6-12b-runtime"
exec 9>"$repo/outputs/.k6-12b-runtime/standalone-gpu.lock"
flock -n 9 || { printf 'A standalone K6 run already holds the local launch lock.\n' >&2; exit 2; }
mkdir "$dest"
mkdir "$dest/wandb"
install -m 644 "$runner" "$dest/runner.py"
install -m 644 "$0" "$dest/launch.sh"
printf '%s\n' "$image" > "$dest/runtime-image.txt"
git rev-parse HEAD > "$dest/code-revision.txt"

if docker run --rm --name "$run_id" --gpus device=0 --ipc=host \
    --user "$(id -u):$(id -g)" \
    --mount "type=bind,source=$dest,target=/work" \
    --mount "type=bind,source=$dest/wandb,target=/logs/wandb" \
    --mount "type=bind,source=$data,target=/data,readonly" \
    --mount "type=bind,source=$model,target=/model,readonly" \
    --mount "type=bind,source=$repo/.env,target=/run/secrets/experiment.env,readonly" \
    -e HOME=/work -e "USER=$(id -un)" -e "LOGNAME=$(id -un)" -e HF_HUB_OFFLINE=1 -e HF_HOME=/work/huggingface \
    -e TORCHINDUCTOR_CACHE_DIR=/work/inductor -e TRITON_CACHE_DIR=/work/triton \
    -e "K6_CODE_REVISION=$(cat "$dest/code-revision.txt")" \
    --workdir /work --entrypoint /opt/venv/bin/python "$image" \
    -u /work/runner.py "$mode" --run-id "$run_id" 2>&1 | tee "$dest/console.log"; then
    rc=0
else
    rc=$?
fi
printf '%s\n' "$rc" > "$dest/exit-code"
exit "$rc"

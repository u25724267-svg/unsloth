#!/usr/bin/env bash
#SBATCH --job-name=k6-unsloth
#SBATCH --partition=gpu
#SBATCH --nodelist=spark-dsfsi
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:gb10:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00

set -euo pipefail

if (( $# != 2 )) || [[ "$1" != pilot && "$1" != full ]]; then
    printf 'Usage: sbatch %s {pilot|full} RUN_ID\n' "$0" >&2
    exit 2
fi
mode=$1
run_id=$2
if [[ ! "$run_id" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]; then
    printf 'Use a run ID containing only letters, digits, dots, underscores, or hyphens.\n' >&2
    exit 2
fi
if [[ -z "${SLURM_JOB_ID:-}" ]] || [[ "$(hostname -s)" != spark-dsfsi ]]; then
    printf 'This launcher needs a Slurm allocation on spark-dsfsi, where the data and image live.\n' >&2
    exit 2
fi

cd /home/casper/unsloth
if [[ -e "outputs/$run_id" || -L "outputs/$run_id" ]]; then
    printf 'Output already exists for run %s. Choose a new ID.\n' "$run_id" >&2
    exit 2
fi
dataset=Data/gemma4-k6/mixture-p2-v2
launcher=outputs/.k6-runtime/launch.sh
if [[ ! -r "$dataset/train_meta.json" || ! -r "$dataset/validation_meta.json" || ! -r "$launcher" || ! -r .env ]]; then
    printf 'Check that the K6 manifests, existing runtime launcher, and .env are readable on the Spark.\n' >&2
    exit 2
fi

printf 'Slurm job %s, node %s, data %s, run %s\n' "$SLURM_JOB_ID" "$(hostname -s)" "$PWD/$dataset" "$run_id"
if [[ "$mode" == pilot ]]; then
    exec bash "$launcher" "$run_id" --smoke
fi
exec bash "$launcher" "$run_id"

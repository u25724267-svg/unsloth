# Gemma 4 12B Unified QLoRA on the Spark

Use `scripts/k6_12b_spark.sbatch` for jobs on `spark-dsfsi`. The script requests one GB10 in the `gpu` partition and uses the existing ARM64 Unsloth container. K6 `mixture-p2-v2` stays under `Data/gemma4-k6/`. The pinned Hugging Face snapshot stays under `Data/models/gemma-4-12b-it/55cdba0740a9765956f49501f689a66b098feda3/`. The launcher requires the download's `verified-model.json` before starting.

The [Unsloth 12B text recipe](https://github.com/unslothai/notebooks/blob/2362e6c4e2024c494277fdf84a289c2e001eae53/python_scripts/Gemma4_%2812B%29_Text.py) supplies rank and alpha 8, dropout 0, batch 1 with four accumulation steps, five warmup steps, linear decay, 8-bit AdamW, weight decay 0.001, and seed 3407. This run uses its longer-run learning rate of `2e-5`, double-quantized NF4 with BF16 compute, 4,096-token packing, and assistant-only loss. The full training run takes one epoch.

Before submitting each job, sync the [shared run log](../EXPERIMENT_RUN_LOG.md), publish the claim with the run ID and provenance, and keep that row current. Submit from the repository root. W&B uses `dsfsi/unsloth-sft-runs` and reads its key from the existing `.env`.

```bash
mkdir -p outputs/slurm
pilot=gemma4-12b-k6-p2-nf4-r8-spark-pilot-v1
job=$(sbatch --parsable --time=00:45:00 --output="$PWD/outputs/slurm/%x-%j.out" \
  scripts/k6_12b_spark.sbatch pilot "$pilot")
squeue -j "$job"
tail -F "outputs/slurm/k6-gemma4-12b-$job.out"
```

The pilot runs 24 optimizer updates on a deterministic language/task sample that includes the longest source records. Inspect finite loss and gradients, peak reserved memory, steady-state throughput, and the saved adapter. Use measured throughput to set the full job's wall time. The full job uses a fixed validation subset at quarter-epoch intervals. A resume uses the full run's existing ID, checkpoint directory name, and W&B run ID.

```bash
full=gemma4-12b-k6-p2-nf4-r8-spark-1epoch-v1
sbatch --output="$PWD/outputs/slurm/%x-%j.out" scripts/k6_12b_spark.sbatch full "$full"
# Resume the same run when needed, using an existing checkpoint-N directory.
# sbatch --output="$PWD/outputs/slurm/%x-%j.out" scripts/k6_12b_spark.sbatch full "$full" checkpoint-N
```

After training, the evaluation mode compares the frozen NF4 base with the final adapter on all 23,470 validation examples. It writes losses by language, task, and language/task pair to `outputs/<evaluation-run-id>/evaluation.json`. Claim this evaluation separately before submitting it.

```bash
sbatch --output="$PWD/outputs/slurm/%x-%j.out" scripts/k6_12b_spark.sbatch \
  evaluate gemma4-12b-k6-p2-nf4-r8-spark-eval-v1 "$full"
```

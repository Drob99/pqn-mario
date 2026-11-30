#!/bin/bash
# Step01: CUDA check + env throughput benchmark on 1 A100 with 16 CPUs (the most CPUs Ibex lets a
# job request per A100 GPU; see docs/ibex_notes.md). Submit from glogin, at the repo root:
#   sbatch slurm/bench_env.sbatch
#SBATCH --job-name=step01_bench_env
#SBATCH --time=00:15:00
#SBATCH --gpus=1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=runs/step01_bench/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
echo "START $(date -Is) host=$(hostname) job=$SLURM_JOB_ID commit=$(git rev-parse --short HEAD)"
lscpu | grep -E '^(Model name|Thread\(s\) per core|Core\(s\) per socket|Socket\(s\)):'
echo "CPUs usable: $(python -c 'import os; print(len(os.sched_getaffinity(0)))')"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python scripts/check_cuda.py
python scripts/bench_env.py --num-envs 1 8 16 32
python scripts/plot_throughput.py
echo "END $(date -Is)"

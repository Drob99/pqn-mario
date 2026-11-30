#!/bin/bash
# Step02a: starter DDQN baseline throughput + learner timings on 1 A100 with 4 CPUs (the baseline
# uses 1 env, so it needs few cores). Submit from glogin, at the repo root:
#   sbatch slurm/bench_step02.sbatch
#SBATCH --job-name=step02_bench
#SBATCH --time=00:45:00
#SBATCH --gpus=1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=runs/step02_bench/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
echo "START $(date -Is) host=$(hostname) job=$SLURM_JOB_ID commit=$(git rev-parse --short HEAD)"
lscpu | grep -E '^Model name:'
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python scripts/bench_learner.py
python scripts/bench_ddqn.py
echo "END $(date -Is)"

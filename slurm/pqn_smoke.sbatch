#!/bin/bash
# Step 03a: PQN smoke runs, 1M env steps each (summed over 16 envs), as a 6-task array.
# Task -> run mapping lives in scripts/train_pqn.py (SMOKE_GRID); see it with --print-grid.
# Walltime: step-02b estimate 1,792 steps/s -> 9.3 min per 1M steps; ~2x margin -> 20 min.
# 16 CPUs = 16 env worker processes (the observed cap per A100). Submit from the repo root:
#   sbatch slurm/pqn_smoke.sbatch
#SBATCH --job-name=pqn_smoke
#SBATCH --array=0-5
#SBATCH --time=00:20:00
#SBATCH --gpus=1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=runs/pqn_smoke/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
echo "START $(date -Is) host=$(hostname) job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} commit=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name --format=csv,noheader
python scripts/train_pqn.py --array-index "$SLURM_ARRAY_TASK_ID" --total-env-steps 1000000
echo "END $(date -Is)"

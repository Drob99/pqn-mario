#!/bin/bash
# Step 06a Part A: PQN data-reuse diagnostic, 6 tasks (scripts/train_pqn.py DIAG_GRID; --grid diag --print-grid).
# 1M env steps each, 16 envs. A100 or V100 (budget is in env steps; GPU type only changes wall-clock).
# Smoke runs took 12-16 min on V100 (12 CPUs); v1 does 4x the gradient steps -> 45 min.
#   sbatch slurm/pqn_diag.sbatch
#SBATCH --job-name=pqn_diag
#SBATCH --array=0-5
#SBATCH --time=00:45:00
#SBATCH --gpus=1
#SBATCH --constraint=a100|v100
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --output=runs/pqn_diag/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
echo "START $(date -Is) host=$(hostname) job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} commit=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name --format=csv,noheader
python scripts/train_pqn.py --grid diag --array-index "$SLURM_ARRAY_TASK_ID" --total-env-steps 1000000 --experiment pqn_diag
echo "END $(date -Is)"

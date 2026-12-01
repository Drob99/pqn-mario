#!/bin/bash
# Step 08c Variation 1 (lambda): the method config (pqn_mario, LN on, clipping 10) with lambda = 0, seeds 0-2
# (scripts/train_pqn.py VAR_LAMBDA_GRID; --grid var_lambda --print-grid). The lambda = 0.65 arm is cand5m_pqn/ln_on.
# 5M env steps, 16 envs, checkpoint every 250k. From scratch. No 2-1 evaluation in training.
# Walltime: slowest cand5m_pqn/ln_on run 864.4 steps/s (seed 2) -> 1.61 h per 5M; lambda does not change the
# compute per step (same backward recursion), so 3 h (1.9x).
#   sbatch slurm/var_lambda.sbatch
#SBATCH --job-name=var_lambda
#SBATCH --array=0-2
#SBATCH --time=03:00:00
#SBATCH --gpus=1
#SBATCH --constraint=a100|v100
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --output=runs/var_lambda/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
echo "START $(date -Is) host=$(hostname) job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} commit=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name --format=csv,noheader
python scripts/train_pqn.py --grid var_lambda --array-index "$SLURM_ARRAY_TASK_ID" --total-env-steps 5000000 --experiment var_lambda
echo "END $(date -Is)"

#!/bin/bash
# Experiment B (docs/preregistration.md §f, §i): lambda 1, 0.9, 0.35, 0.5,
# three seeds each, in the registered priority order (scripts/train_pqn.py LAMBDA_SWEEP_GRID).
# The lambda 0 and 0.65 arms already exist. Each task trains from scratch for 5M env steps.
# Before submitting from a fresh clone: mkdir -p runs/var_lambda
#   sbatch slurm/lambda_sweep.sbatch
# Same resources and walltime as the completed 5M PQN runs.
#SBATCH --job-name=lambda_sweep
#SBATCH --array=0-11%6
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
python scripts/train_pqn.py --grid lambda_sweep --array-index "$SLURM_ARRAY_TASK_ID" --total-env-steps 5000000 --experiment var_lambda
echo "END $(date -Is)"

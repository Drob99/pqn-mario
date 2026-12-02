#!/bin/bash
# Step 09b Experiment B (docs/preregistration.md §f): the method config (pqn_mario) with lambda 1, 0.9, 0.35 or 0.5,
# seeds 0-2 (scripts/train_pqn.py LAMBDA_SWEEP_GRID; --grid lambda_sweep --print-grid). Task order = §i priority:
# tasks 0-2: lambda 1, 3-5: lambda 0.9, 6-8: lambda 0.35, 9-11: lambda 0.5. The lambda = 0.65 arm is
# cand5m_pqn/ln_on and the lambda = 0 arm is var_lambda/lam0 (slurm/var_lambda.sbatch, job 56868178).
# 5M env steps, 16 envs, checkpoint every 250k. From scratch. No 2-1 evaluation in training.
# Same resources as var_lambda.sbatch. git_commit is recorded at the start of the run (src/pqn.py, step 09).
# Walltime: lambda does not change the compute per step (same backward recursion). Measured at 8 epochs:
# 846-1054 steps/s (cand5m) -> 1.3-1.6 h, slowest ever 605.8 (pqn_diag v1) -> 2.29 h. 3 h covers the worst case.
# Throttle %6: at most 6 tasks at once (6 GPUs, 72 CPUs; per-user limit 24 GPUs, 1300 CPUs, QoS global_limits).
# Logs go to runs/var_lambda/lam{100,090,035,050}/<seed>/; runs/var_lambda/ must exist before submission.
#   mkdir -p runs/var_lambda && sbatch slurm/lambda_sweep.sbatch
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

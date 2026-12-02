#!/bin/bash
# Step 09d Experiment B (docs/preregistration.md §f): the method config (pqn_mario) with lambda 1, 0.9, 0.35, 0.5, seeds 0-2
# (scripts/train_pqn.py LAMBDA_SWEEP_GRID; --grid lambda_sweep --print-grid). Task order = §i priority: 0-2 lambda 1 (tier 1),
# 3-5 lambda 0.9, 6-8 lambda 0.35 (tier 2), 9-11 lambda 0.5 (tier 3); lambda 0.65 = cand5m_pqn/ln_on, lambda 0 = var_lambda/lam0.
# Run from Omar's account (§i fallback: Abdou has no Ibex access). 5M env steps, 16 envs, checkpoint every 250k.
# Same resources as cand5m_pqn. git_commit is recorded at the start of the run (src/pqn.py, step 09).
# Walltime: lambda does not change the cost of a step; every run here has 8 epochs, like cand5m_pqn and lam0:
# 1.3-1.6 h measured (cand5m, var_lambda/lam0), slowest 8-epoch speed ever 605.8 steps/s -> 2.29 h; 3 h covers it.
# Throttle %12: all 12 may run at once (12 GPUs, 144 CPUs; per-user limit 24 GPUs, 1300 CPUs, QoS global_limits).
#   sbatch slurm/var_lambda_sweep.sbatch   (slurm/var_lambda.sbatch is the step-08c lambda = 0 script, kept as run)
#SBATCH --job-name=var_lambda_sweep
#SBATCH --array=0-11%12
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

#!/bin/bash
# Step 09b Experiment C (docs/preregistration.md §g): the method config (pqn_mario) with num_epochs 2 or 4, seeds 0-2
# (scripts/train_pqn.py VAR_EPOCHS_GRID; --grid var_epochs --print-grid). Tasks 0-2: epochs 2 (§i tier 1),
# tasks 3-5: epochs 4 (tier 2); the 8-epoch arm is cand5m_pqn/ln_on. 5M env steps, 16 envs, checkpoint every 250k.
# Same resources as cand5m_pqn. git_commit is recorded at the start of the run (src/pqn.py, step 09).
# Walltime: fewer epochs only make a run faster. Measured: 2 epochs 1085-1402 steps/s (pqn_smoke/diag) -> 1.0-1.3 h;
# 8 epochs 846-1054 (cand5m) -> 1.3-1.6 h, slowest ever 605.8 (pqn_diag v1) -> 2.29 h. 3 h covers the worst case.
# Throttle %6: all 6 tasks may run at once (6 GPUs, 72 CPUs; per-user limit 24 GPUs, 1300 CPUs, QoS global_limits).
#   sbatch slurm/var_epochs.sbatch
#SBATCH --job-name=var_epochs
#SBATCH --array=0-5%6
#SBATCH --time=03:00:00
#SBATCH --gpus=1
#SBATCH --constraint=a100|v100
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --output=runs/var_epochs/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
echo "START $(date -Is) host=$(hostname) job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} commit=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name --format=csv,noheader
python scripts/train_pqn.py --grid var_epochs --array-index "$SLURM_ARRAY_TASK_ID" --total-env-steps 5000000 --experiment var_epochs
echo "END $(date -Is)"

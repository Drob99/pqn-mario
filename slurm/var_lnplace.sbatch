#!/bin/bash
# Step 11 Variation 2 (docs/preregistration.md §c): the method config (pqn_mario) with LayerNorm only after the
# 512-unit dense layer (placement="dense") or only after the convs (placement="conv"), seeds 0-2
# (scripts/train_pqn.py VAR_LNPLACE_GRID; --grid var_lnplace --print-grid). Tasks 0-2: pqn_ln_dense (§i tier 1),
# tasks 3-5: pqn_ln_conv (tier 2); the LN-everywhere arm is cand5m_pqn/ln_on, no-LN is cand5m_pqn/ln_off.
# 5M env steps, 16 envs, checkpoint every 250k. Same resources as var_epochs / cand5m_pqn. Official runs (Ibex);
# Selim's KW61145 runs are a replication. git_commit is recorded at the start of the run (src/pqn.py, step 09).
# Walltime: 8 epochs measured 734-1054 steps/s (cand5m, var_lambda, var_epochs) -> 1.3-1.9 h; slowest ever 605.8
# (pqn_diag v1) -> 2.29 h. 3 h covers the worst case. Fewer LayerNorms only make a step cheaper.
#   sbatch slurm/var_lnplace.sbatch
#SBATCH --job-name=var_lnplace
#SBATCH --array=0-5
#SBATCH --time=03:00:00
#SBATCH --gpus=1
#SBATCH --constraint=a100|v100
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --output=runs/var_lnplace/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
echo "START $(date -Is) host=$(hostname) job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} commit=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name --format=csv,noheader
python scripts/train_pqn.py --grid var_lnplace --array-index "$SLURM_ARRAY_TASK_ID" --total-env-steps 5000000 --experiment var_lnplace
echo "END $(date -Is)"

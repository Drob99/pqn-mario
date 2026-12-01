#!/bin/bash
# Step 07c final candidates, PQN: pqn_mario (Table-5 clipping 10), 6 tasks = LN on (method) / LN off (ablation)
# x seeds 0, 1, 2 (scripts/train_pqn.py CAND5M_GRID; --grid cand5m --print-grid). 5M env steps, 16 envs,
# checkpoint every 250k (for held-out evaluation curves later). From scratch. No 2-1 evaluation in training.
# Walltime: slowest measured pqn_mario-type run 833.6 steps/s (07b stress ln_on/0) -> 1.67 h per 5M; 3 h (1.8x).
#   sbatch slurm/cand5m_pqn.sbatch
#SBATCH --job-name=cand5m_pqn
#SBATCH --array=0-5
#SBATCH --time=03:00:00
#SBATCH --gpus=1
#SBATCH --constraint=a100|v100
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --output=runs/cand5m_pqn/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
echo "START $(date -Is) host=$(hostname) job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} commit=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name --format=csv,noheader
python scripts/train_pqn.py --grid cand5m --array-index "$SLURM_ARRAY_TASK_ID" --total-env-steps 5000000 --experiment cand5m_pqn
echo "END $(date -Is)"

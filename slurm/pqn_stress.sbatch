#!/bin/bash
# Step 07b stress test "pqn_stress": pqn_mario with gradient clipping OFF, LN on/off x seeds 0, 1
# (scripts/train_pqn.py STRESS_GRID; --grid stress --print-grid). 1M env steps each, 16 envs.
# A100 or V100 (budget in env steps). A task that goes non-finite stops cleanly (summary.json).
# Walltime: the slowest measured 8-epoch run was 606 steps/s (06a v1 seed 1) -> 27.5 min per 1M; x2 = 55 min.
#   sbatch slurm/pqn_stress.sbatch
#SBATCH --job-name=pqn_stress
#SBATCH --array=0-3
#SBATCH --time=00:55:00
#SBATCH --gpus=1
#SBATCH --constraint=a100|v100
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --output=runs/pqn_stress/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
echo "START $(date -Is) host=$(hostname) job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} commit=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name --format=csv,noheader
python scripts/train_pqn.py --grid stress --array-index "$SLURM_ARRAY_TASK_ID" --total-env-steps 1000000 --experiment pqn_stress
echo "END $(date -Is)"

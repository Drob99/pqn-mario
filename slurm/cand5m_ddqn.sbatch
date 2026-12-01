#!/bin/bash
# Step 07c final candidates, DDQN baseline: the unchanged starter train_agent from scratch (scripts/ddqn_ref.py:
# eps_start 1.0, guarded + logged env, starter evaluation off, save_policy snapshot every 250k).
# 3 tasks: task i = seed i (0, 1, 2) -> runs/cand5m_ddqn/<seed>/. 5M env steps each.
# Walltime: slowest measured DDQN 128.0 steps/s (ddqn_ref/1, V100) -> 10.9 h per 5M; 24 h (2.2x; 07c-amend:
# 16 h was only 1.47x, and 06a saw ~40% slowdown on a shared node).
# 1 env, so 4 CPUs (as in 03a/06a).
#   sbatch slurm/cand5m_ddqn.sbatch
#SBATCH --job-name=cand5m_ddqn
#SBATCH --array=0-2
#SBATCH --time=24:00:00
#SBATCH --gpus=1
#SBATCH --constraint=a100|v100
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=runs/cand5m_ddqn/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
SEED=$SLURM_ARRAY_TASK_ID
echo "START $(date -Is) host=$(hostname) job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} seed=$SEED commit=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name --format=csv,noheader
python scripts/ddqn_ref.py --total-env-steps 5000000 --seed "$SEED" --experiment cand5m_ddqn
echo "END $(date -Is)"

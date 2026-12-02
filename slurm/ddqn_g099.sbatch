#!/bin/bash
# Step 11c supplementary baseline ddqn_g099 (docs/preregistration.md §k): cand5m_ddqn with gamma 0.99 only.
# The unchanged starter train_agent from scratch (scripts/ddqn_ref.py: eps_start 1.0, guarded + logged env, starter
# evaluation off, save_policy snapshot every 250k); --gamma 0.99 replaces only gamma (tests/test_ddqn_gamma.py).
# 3 tasks: task i = seed i (0, 1, 2) -> runs/ddqn_g099/<seed>/. 5M env steps each. Descriptive only, shown next to
# the official baseline cand5m_ddqn, never instead of it. git_commit is recorded at the start (scripts/ddqn_ref.py).
# Walltime: cand5m_ddqn took 10.6-11.2 h (124-131 steps/s); gamma does not change the compute; 24 h as cand5m_ddqn.
# 1 env, so 4 CPUs (as in 03a/06a).
#   sbatch slurm/ddqn_g099.sbatch
#SBATCH --job-name=ddqn_g099
#SBATCH --array=0-2
#SBATCH --time=24:00:00
#SBATCH --gpus=1
#SBATCH --constraint=a100|v100
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=runs/ddqn_g099/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
SEED=$SLURM_ARRAY_TASK_ID
echo "START $(date -Is) host=$(hostname) job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} seed=$SEED commit=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name --format=csv,noheader
python scripts/ddqn_ref.py --total-env-steps 5000000 --seed "$SEED" --experiment ddqn_g099 --gamma 0.99
echo "END $(date -Is)"

#!/bin/bash
# Step 03a: DDQN reference, the unchanged starter train_agent from scratch, 1M env steps, seed 0,
# with the 2-1 guard and the PQN episodes.csv log (scripts/ddqn_ref.py).
# Walltime: 155.8 steps/s (step 02a) -> 107 min per 1M steps; ~2x margin -> 3 h 45 min.
# 1 env, so 4 CPUs are enough (as in step 02a). Submit from the repo root:
#   sbatch slurm/ddqn_ref.sbatch
#SBATCH --job-name=ddqn_ref
#SBATCH --time=03:45:00
#SBATCH --gpus=1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=runs/ddqn_ref/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
echo "START $(date -Is) host=$(hostname) job=$SLURM_JOB_ID commit=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name --format=csv,noheader
python scripts/ddqn_ref.py --total-env-steps 1000000 --seed 0
echo "END $(date -Is)"

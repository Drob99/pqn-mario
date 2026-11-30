#!/bin/bash
# Step 06a Part B: starter DDQN family, 1M counted env steps each (agent + exploration-phase steps).
#   task 0: DDQN + Explore-Go (uniform, K=136) seed 0 -> runs/ddqn_explore_go/0
#   task 1: DDQN + Explore-Go (uniform, K=136) seed 1 -> runs/ddqn_explore_go/1
#   task 2: plain DDQN seed 1                          -> runs/ddqn_ref/1   (seed 0 = job 56792597)
# Walltime: DDQN measured 132 steps/s on V100 (56792597) -> ~126 min per 1M; ~2x -> 4 h 30 min.
#   sbatch slurm/ddqn_family.sbatch
#SBATCH --job-name=ddqn_family
#SBATCH --array=0-2
#SBATCH --time=04:30:00
#SBATCH --gpus=1
#SBATCH --constraint=a100|v100
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=runs/ddqn_family/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
echo "START $(date -Is) host=$(hostname) job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} commit=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name --format=csv,noheader
case "$SLURM_ARRAY_TASK_ID" in
  0) python scripts/ddqn_explore_go.py --budget 1000000 --seed 0 ;;
  1) python scripts/ddqn_explore_go.py --budget 1000000 --seed 1 ;;
  2) python scripts/ddqn_ref.py --total-env-steps 1000000 --seed 1 ;;
esac
echo "END $(date -Is)"

#!/bin/bash
# Step 06a Part B evaluation: 20 episodes at epsilon 0.05 per checkpoint on V = 3-1 and on 1-1 (CPU only).
# Submit with a dependency on the training jobs, e.g.
#   sbatch --dependency=afterok:<ddqn_ref job>:<ddqn_family array job> slurm/eval_validation.sbatch
#SBATCH --job-name=eval_validation
#SBATCH --partition=batch
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=runs/eval_validation/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
echo "START $(date -Is) host=$(hostname) job=$SLURM_JOB_ID commit=$(git rev-parse --short HEAD)"
python scripts/eval_validation.py
echo "END $(date -Is)"

#!/bin/bash
# Tasks 0-2: staged; 3-5: linear; 6-8: cosine. Each uses seeds 0-2.
# Select a different set with sbatch --array=... slurm/lambda_decay.sbatch.
# 5M env steps per task with the Mario PQN config. Recent runs took up to 1.9 h.
# Training outputs go to runs/lambda_decay/<array job id>/<schedule>/<seed>/.
#SBATCH --job-name=pqn_lambda_decay
#SBATCH --array=0-2
#SBATCH --time=03:00:00
#SBATCH --gpus=1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --output=runs/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
echo "START $(date -Is) host=$(hostname) job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} commit=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name --format=csv,noheader
python scripts/train_pqn.py --grid lambda_decay --array-index "$SLURM_ARRAY_TASK_ID" --total-env-steps 5000000 \
    --experiment "lambda_decay/${SLURM_ARRAY_JOB_ID}"
echo "END $(date -Is)"

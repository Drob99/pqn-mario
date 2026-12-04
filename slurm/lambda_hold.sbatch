#!/bin/bash
# Submit one array per schedule. The argument selects linear (0), cosine (1), or normal (2).
# Array tasks 0-2 select seeds 0-2. Each schedule uses one GPU at a time.
#SBATCH --job-name=pqn_lambda_hold
#SBATCH --array=0-2%1
#SBATCH --time=03:00:00
#SBATCH --gpus=1
#SBATCH --constraint=a100|v100
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --output=runs/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
case "${1:-}" in
    0|1|2) schedule_index=$1 ;;
    *) echo 'Pass schedule index 0 (linear), 1 (cosine), or 2 (normal)' >&2; exit 2 ;;
esac
array_index=$((3 * schedule_index + SLURM_ARRAY_TASK_ID))
export PYTHONDONTWRITEBYTECODE=1
source scripts/env.sh
echo "START $(date -Is) host=$(hostname) job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} commit=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name --format=csv,noheader
python -c 'import torch; torch.cuda.init()'
python scripts/train_pqn.py --grid lambda_hold --array-index "$array_index" --total-env-steps 5000000 \
    --experiment "lambda_hold/${SLURM_ARRAY_JOB_ID}"
echo "END $(date -Is)"

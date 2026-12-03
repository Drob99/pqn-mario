#!/bin/bash
# muhammet-02/03: held-out evaluation (docs/preregistration.md §d, §j).
# CPU job array over conditions × seeds (+ one random reference task).
# Task list: python scripts/eval_heldout.py --print-tasks
# Checkpoints are read in place from Omar's runs (docs/checkpoint_access.md):
#   HELDOUT_RUNS_ROOT=/ibex/user/abdaob0b/cs224-mario/runs
# Blind rule: do NOT submit until Omar posts "submission fixed at <hash>" (muhammet-03).
# Ask before submitting (docs/TEAM.md). Size the walltime from the 1-1 dry run in muhammet-02.
#   sbatch slurm/eval_heldout.sbatch
# FROZEN (step 12e): the held-out evaluation is done and its results are in the data freeze 83384c9. Do NOT rerun it:
# 2-1 is the held-out stage, and every new look at it is a look we did not pre-register. The array range
# matches the 40 tasks of `python scripts/eval_heldout.py --print-tasks` (13 conditions x 3 seeds + 1 random = 40 tasks, indices 0-39)
# only so that the file agrees with the script.
#SBATCH --job-name=eval_heldout
#SBATCH --partition=batch
#SBATCH --array=0-39
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=runs/eval_heldout/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p runs/eval_heldout results/heldout
source scripts/env.sh
export HELDOUT_RUNS_ROOT="${HELDOUT_RUNS_ROOT:-/ibex/user/abdaob0b/cs224-mario/runs}"
echo "START $(date -Is) host=$(hostname) job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} commit=$(git rev-parse --short HEAD) stage=2-1"
python scripts/eval_heldout.py --array-index "$SLURM_ARRAY_TASK_ID" --stage 2-1 --episodes 10 \
  --out-dir results/heldout
echo "END $(date -Is)"

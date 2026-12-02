#!/usr/bin/env bash
# Run Experiment B directly on a four-GPU workstation (no Slurm).
# Start inside tmux so SSH disconnects do not stop the training:
#   tmux new-session -d -s pqn-lambda 'bash scripts/run_lambda_workstation.sh'
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
experiment="${EXPERIMENT:-var_lambda}"
total_steps="${TOTAL_ENV_STEPS:-5000000}"
task_count="${TASK_COUNT:-12}"
mkdir -p "runs/$experiment" runs/var_lambda
exec 9>runs/var_lambda/.workstation.lock
flock -n 9 || { echo 'A lambda sweep is already running'; exit 1; }

gpu_count="${GPU_COUNT:-4}"
if ((gpu_count < 1 || gpu_count > 4)); then
  echo 'GPU_COUNT must be 1, 2, 3, or 4' >&2
  exit 2
fi
if ((task_count < 1 || task_count > 12)); then
  echo 'TASK_COUNT must be between 1 and 12' >&2
  exit 2
fi

run_worker() {
  local gpu="$1" idx log
  for ((idx=gpu; idx<task_count; idx+=gpu_count)); do
    log="runs/${experiment}/workstation_task_${idx}_gpu_${gpu}.out"
    echo "START task=${idx} gpu=${gpu} time=$(date -Is) log=${log}"
    if CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      python scripts/train_pqn.py --grid lambda_sweep --array-index "$idx" \
      --total-env-steps "$total_steps" --experiment "$experiment" >"$log" 2>&1; then
      echo "DONE task=${idx} gpu=${gpu} time=$(date -Is)"
    else
      echo "FAILED task=${idx} gpu=${gpu} time=$(date -Is); see ${log}" >&2
      return 1
    fi
  done
}

pids=()
for ((gpu=0; gpu<gpu_count; gpu++)); do
  run_worker "$gpu" &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
echo "SWEEP_END status=${status} time=$(date -Is)"
exit "$status"

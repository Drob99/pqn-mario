#!/bin/bash
# Step01 checks, run inside an interactive GPU allocation started from glogin, e.g.
#   srun --time=00:20:00 --gpus=1 --cpus-per-task=16 --mem=64G bash slurm/step01_smoke.sh
# Order: CUDA check, vec-env correctness tests, throughput + reward-stats benchmark.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
echo "START $(date -Is) host=$(hostname) job=${SLURM_JOB_ID:-none} cpus_per_task=${SLURM_CPUS_PER_TASK:-?}"
lscpu | grep -E '^(Model name|Thread\(s\) per core|Core\(s\) per socket|Socket\(s\)):'
echo "affinity: $(python -c 'import os; print(len(os.sched_getaffinity(0)))') CPUs"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python scripts/check_cuda.py
python scripts/test_vec_env.py
python scripts/bench_env.py
echo "END $(date -Is)"

#!/usr/bin/env bash
# Wait for the direct GPU sweep, then export its logs and score all completed runs.
set -euo pipefail
cd "$(dirname "$0")/.."
while tmux has-session -t pqn-lambda 2>/dev/null; do
  sleep 60
done
source scripts/env.sh
echo "POSTPROCESS_START $(date -Is)"
python scripts/export_data.py
python scripts/analyse_lambda_sweep.py
echo "POSTPROCESS_END $(date -Is)"

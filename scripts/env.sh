# Source this file (do not run it) from every script and sbatch file:  source scripts/env.sh
# It is the one place that sets up Python for this repo:
#   - activates the uv venv built in step00;
#   - puts starter/ and the repo root on PYTHONPATH, so `from mario_env import make_env` and
#     `from src.vec_env import make_vec_env` work without copying starter code (CLAUDE.md rule).
# Paths are absolute (derived from this file's location), so it works from any working directory.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO_ROOT
source "$REPO_ROOT/.venv/bin/activate"
export PYTHONPATH="$REPO_ROOT/starter:$REPO_ROOT"

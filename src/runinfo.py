"""Metadata every run records (CLAUDE.md "Compute rules"): git commit, machine, Slurm job.

Kept in one place so every script logs the same fields to runs/<experiment>/<seed>/summary.json.
"""
import json
import os
import platform
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def git_commit() -> str:
    """Current commit hash, with '-dirty' appended if tracked files have uncommitted changes."""
    def git(*args: str) -> str:
        return subprocess.run(['git', *args], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    dirty = git('status', '--porcelain', '--untracked-files=no')
    return git('rev-parse', 'HEAD') + ('-dirty' if dirty else '')


def machine_info() -> dict:
    """Host, CPU model, number of CPUs this process may use, and the Slurm job id."""
    with open('/proc/cpuinfo') as f:
        cpu_model = next((line.split(':', 1)[1].strip() for line in f if line.startswith('model name')),
                         'unknown')
    return {'host': platform.node(), 'cpu_model': cpu_model,
            'cpus_allocated': len(os.sched_getaffinity(0)),
            'slurm_job_id': os.environ.get('SLURM_JOB_ID')}


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str) + '\n')

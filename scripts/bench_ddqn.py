"""Throughput of the unchanged starter DDQN baseline, and where its time goes (step02a).

Why: the cost model (step02b) needs the baseline's real training speed, and we need to know whether
it is limited by the emulator (env.step) or by learning (agent.learn: one gradient step per env step).
We call starter train.train_agent as-is and only change module settings, so we measure the real
training loop, not a copy of it.

Run (GPU node): source scripts/env.sh && python scripts/bench_ddqn.py
"""
import cProfile
import dataclasses
import pstats
import subprocess
import time

import torch

import train  # starter/train.py
from mario_env import seed_everything
from src.runinfo import REPO_ROOT, git_commit, machine_info, write_json

TOTAL_STEPS = 50_000
WARMUP_STEPS = 300  # unmeasured: lazy imports, CUDA/cuBLAS set-up
RUN_DIR = REPO_ROOT / 'runs' / 'bench_ddqn' / str(train.SEED)


def configure_starter() -> train.AgentConfig:
    """From scratch, as CLAUDE.md requires for the baseline; no evaluation or snapshots inside the run."""
    train.INIT = None
    train.TOTAL_STEPS = TOTAL_STEPS
    train.OUT_DIR = RUN_DIR / 'checkpoints'
    train.EVAL_EVERY = train.SNAPSHOT_EVERY = TOTAL_STEPS + 1
    return dataclasses.replace(train.CONFIG, eps_start=1.0)


def warm_up(cfg: train.AgentConfig) -> None:
    """A tiny run that also learns, so one-time start-up costs stay out of the measurements."""
    train.train_agent(dataclasses.replace(cfg, min_buffer_size=100), WARMUP_STEPS)


def timed_run(cfg: train.AgentConfig, profiler: cProfile.Profile | None) -> float:
    """Train for TOTAL_STEPS from a fresh seed; return wall seconds."""
    seed_everything(train.SEED)
    t0 = time.perf_counter()
    if profiler is not None:
        profiler.enable()  # not runcall: under Python 3.13 runcall did not record train_agent
    train.train_agent(cfg, TOTAL_STEPS)
    if profiler is not None:
        profiler.disable()
    return time.perf_counter() - t0


def time_split(profiler: cProfile.Profile) -> dict:
    """Cumulative seconds of every function train_agent calls directly (env.step, agent.learn, ...)."""
    stats = pstats.Stats(profiler).stats  # {(file, line, name): (calls, prim_calls, tottime, cumtime, callers)}
    loop = next(k for k in stats if k[2] == 'train_agent')
    split = {f'{k[2]} ({k[0].rsplit("/", 1)[-1]})': round(v[3], 1)
             for k, v in stats.items() if loop in v[4]}
    # select_action is decorated with @torch.no_grad, so the profiler sees the decorator's wrapper.
    split = {('select_action (torch.no_grad wrapper)' if n.startswith('decorate_context') else n): t
             for n, t in split.items()}
    return dict(sorted(split.items(), key=lambda kv: -kv[1]))


def nvidia_smi_used_mib() -> str:
    """GPU memory this process holds (CUDA context + PyTorch cache), as nvidia-smi sees it."""
    out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'],
                         capture_output=True, text=True).stdout
    return out.strip() or 'n/a'


def main() -> None:
    cfg = configure_starter()
    assert cfg.device == 'cuda', 'run this on a GPU node'
    warm_up(cfg)
    wall_plain = timed_run(cfg, None)
    print(f'unprofiled: {TOTAL_STEPS} steps in {wall_plain:.1f} s = {TOTAL_STEPS / wall_plain:.1f} steps/s',
          flush=True)
    profiler = cProfile.Profile()
    wall_prof = timed_run(cfg, profiler)
    split = time_split(profiler)
    print(f'profiled:   {TOTAL_STEPS} steps in {wall_prof:.1f} s; cumulative seconds by callee:', flush=True)
    for name, seconds in split.items():
        print(f'  {seconds:8.1f} s  {100 * seconds / wall_prof:5.1f}%  {name}')
    summary = {
        'config': dataclasses.asdict(cfg), 'git_commit': git_commit(), 'seed': train.SEED, **machine_info(),
        'gpu': torch.cuda.get_device_name(0), 'total_env_steps': 2 * TOTAL_STEPS + WARMUP_STEPS,
        'gradient_steps_per_run': TOTAL_STEPS - cfg.min_buffer_size + 1,
        'wall_clock_s': {'unprofiled': round(wall_plain, 1), 'profiled': round(wall_prof, 1)},
        'steps_per_s': round(TOTAL_STEPS / wall_plain, 1),
        'steps_per_s_profiled': round(TOTAL_STEPS / wall_prof, 1),
        'profiled_split_s': split,
        'peak_gpu_memory_bytes': torch.cuda.max_memory_allocated(),
        'nvidia_smi_pid_used_memory': nvidia_smi_used_mib(),
    }
    write_json(RUN_DIR / 'summary.json', summary)
    write_json(REPO_ROOT / 'results' / 'smoke' / 'ddqn_bench.json', summary)
    print({k: summary[k] for k in ('gpu', 'steps_per_s', 'peak_gpu_memory_bytes', 'nvidia_smi_pid_used_memory')})


if __name__ == '__main__':
    main()

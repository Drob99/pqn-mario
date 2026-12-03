"""Held-out evaluation harness (muhammet-02): preregistration §d / §j.

Develop and dry-run on stage 1-1. Real 2-1 numbers from trained checkpoints only after Omar posts
"submission fixed at <hash>" (muhammet-03). Reuses starter make_env / run_game and submission/agent.py
load_policy (PQN and DDQN). No second loader.

  source scripts/env.sh
  python scripts/eval_heldout.py --print-tasks
  python scripts/eval_heldout.py --stage 1-1 --condition pqn --seed 0 --max-checkpoints 1 --episodes 3 \\
      --out-dir results/heldout/dry_1-1
  python scripts/eval_heldout.py --array-index 0 --stage 2-1   # full job task (muhammet-03)
  python scripts/eval_heldout.py --summarize results/heldout/heldout_2-1.csv
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import re
import sys
import time
from pathlib import Path

import numpy as np

from mario_env import COURSE_MOVEMENT, make_env, run_game
from src.runinfo import REPO_ROOT

ROW_FIELDS = ['condition', 'seed', 'env_steps', 'checkpoint', 'episode', 'n_noops',
              'max_x', 'completed', 'steps', 'wall_s']
# Fixed no-op counts for episodes 1..9 (preregistration §d). Episode 0 has zero no-ops.
N_NOOPS = [0] + [int(np.random.default_rng(1000 + i).integers(1, 31)) for i in range(1, 10)]
K_DEFAULT = 10
SEEDS = (0, 1, 2)
DEFAULT_RUNS_ROOT = Path('/ibex/user/abdaob0b/cs224-mario/runs')

# condition id -> (relative path under runs/, 'steps' = all step_*.pt, 'final' = final.pt only)
CONDITIONS = {
    'pqn': ('cand5m_pqn/ln_on', 'steps'),
    'ddqn': ('cand5m_ddqn', 'steps'),
    'pqn_noln': ('cand5m_pqn/ln_off', 'final'),
    'pqn_lambda0': ('var_lambda/lam0', 'final'),
    'pqn_lambda035': ('var_lambda/lam035', 'final'),
    'pqn_lambda050': ('var_lambda/lam050', 'final'),
    'pqn_lambda090': ('var_lambda/lam090', 'final'),
    'pqn_lambda100': ('var_lambda/lam100', 'final'),
    'pqn_epochs2': ('var_epochs/e2', 'final'),
    'pqn_epochs4': ('var_epochs/e4', 'final'),
    'pqn_ln_dense': ('var_lnplace/ln_dense', 'final'),
    'pqn_ln_conv': ('var_lnplace/ln_conv', 'final'),
    'ddqn_g099': ('ddqn_g099', 'final'),  # preregistration §k: final checkpoint only
}


def load_submission_policy(path: Path | str, device: str = 'cpu'):
    """Load via submission/agent.py (explicit path so starter/agent.py is not shadowed)."""
    sys.path.insert(0, str(REPO_ROOT / 'src'))  # submission/agent.py imports pqn_net
    spec = importlib.util.spec_from_file_location(
        'submission_agent', REPO_ROOT / 'submission' / 'agent.py')
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.load_policy(path, device=device)


def assert_noop_index(policy) -> int:
    idx = policy.actions.index(['NOOP'])
    assert idx == 0, f"NOOP must be index 0, got {idx} in {policy.actions}"
    return idx


class NoopStartPolicy:
    """First n actions are NOOP; then the wrapped policy acts. reset() resets both."""

    def __init__(self, policy, n_noops: int, noop_index: int = 0):
        self.policy, self.n_noops, self.noop_index = policy, int(n_noops), int(noop_index)
        self._emitted = 0

    def reset(self) -> None:
        self._emitted = 0
        self.policy.reset()

    def act(self, obs) -> int:
        if self._emitted < self.n_noops:
            self._emitted += 1
            return self.noop_index
        return self.policy.act(obs)


class RandomPolicy:
    """Uniform random over actions; episode i uses rng seed 2000+i (§d)."""

    def __init__(self, actions, episode: int):
        self.actions = actions
        self.rng = np.random.default_rng(2000 + episode)
        self.prev_action = 0

    def reset(self) -> None:
        self.prev_action = 0

    def act(self, obs) -> int:
        self.prev_action = int(self.rng.integers(len(self.actions)))
        return self.prev_action


def noop_count(episode: int) -> int:
    if episode < 0:
        raise ValueError(episode)
    if episode < len(N_NOOPS):
        return N_NOOPS[episode]
    return int(np.random.default_rng(1000 + episode).integers(1, 31))


def parse_env_steps(checkpoint: Path) -> int:
    if checkpoint.name == 'final.pt':
        return 5_000_000
    m = re.fullmatch(r'step_(\d+)\.pt', checkpoint.name)
    if not m:
        raise ValueError(f'unrecognised checkpoint name: {checkpoint.name}')
    return int(m.group(1))


def list_checkpoints(runs_root: Path, condition: str, seed: int) -> list[Path]:
    rel, kind = CONDITIONS[condition]
    folder = runs_root / rel / str(seed) / 'checkpoints'
    if not folder.is_dir():
        return []
    if kind == 'final':
        p = folder / 'final.pt'
        return [p] if p.exists() else []
    return sorted(folder.glob('step_*.pt'))


def array_tasks() -> list[tuple[str, int]]:
    """One Slurm array task per (condition, seed), plus one random reference task."""
    tasks = [(c, s) for c in CONDITIONS for s in SEEDS]
    tasks.append(('random', 0))
    return tasks


def evaluate(checkpoint_path, loader, stage: str, episodes: int, noop_seeds,
             *, condition: str, seed: int | str) -> list[dict]:
    """Run K episodes; noop_seeds[e] is the no-op count for episode e (or a callable)."""
    policy = loader(checkpoint_path)
    noop_index = assert_noop_index(policy)
    actions = policy.actions
    path = Path(checkpoint_path)
    env_steps = parse_env_steps(path)
    env = make_env(start=stage, one_stage=True, shaped=False, actions=actions)
    rows = []
    try:
        for ep in range(episodes):
            n = noop_seeds(ep) if callable(noop_seeds) else noop_seeds[ep]
            wrapped = NoopStartPolicy(policy, n, noop_index=noop_index)
            t0 = time.perf_counter()
            result = run_game(env, wrapped, actions)
            wall = time.perf_counter() - t0
            rows.append({
                'condition': condition,
                'seed': seed,
                'env_steps': env_steps,
                'checkpoint': str(path),
                'episode': ep,
                'n_noops': n,
                'max_x': int(result['max_x']),
                'completed': int(result['stages_cleared'] >= 1),
                'steps': int(result['steps']),
                'wall_s': round(wall, 4),
            })
    finally:
        env.close()
    return rows


def evaluate_random(stage: str, episodes: int) -> list[dict]:
    actions = [list(a) for a in COURSE_MOVEMENT]
    env = make_env(start=stage, one_stage=True, shaped=False, actions=actions)
    rows = []
    try:
        for ep in range(episodes):
            n = noop_count(ep)
            base = RandomPolicy(actions, ep)
            wrapped = NoopStartPolicy(base, n, noop_index=0)
            t0 = time.perf_counter()
            result = run_game(env, wrapped, actions)
            wall = time.perf_counter() - t0
            rows.append({
                'condition': 'random',
                'seed': '',
                'env_steps': '',
                'checkpoint': '',
                'episode': ep,
                'n_noops': n,
                'max_x': int(result['max_x']),
                'completed': int(result['stages_cleared'] >= 1),
                'steps': int(result['steps']),
                'wall_s': round(wall, 4),
            })
    finally:
        env.close()
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=ROW_FIELDS)
        if new_file:
            w.writeheader()
        for row in rows:
            w.writerow({k: row[k] for k in ROW_FIELDS})


def read_csv_rows(path: Path) -> list[dict]:
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def summarize(rows: list[dict]) -> list[dict]:
    """One row per (condition, env_steps): mean±std over seeds of per-seed means (ddof=1)."""
    from collections import defaultdict
    # group: (condition, env_steps, seed) -> list of episode dicts
    by = defaultdict(list)
    for r in rows:
        by[(r['condition'], r['env_steps'], r['seed'])].append(r)
    # per-seed means
    per_seed = defaultdict(list)  # (condition, env_steps) -> list of (max_x_mean, completion_mean)
    n_episodes = {}
    for (cond, env_steps, seed), eps in by.items():
        max_x = np.mean([float(e['max_x']) for e in eps])
        comp = np.mean([float(e['completed']) for e in eps])
        per_seed[(cond, env_steps)].append((max_x, comp))
        n_episodes[(cond, env_steps)] = len(eps)  # same K for each seed
    out = []
    for (cond, env_steps), vals in sorted(per_seed.items(), key=lambda x: (x[0][0], str(x[0][1]))):
        mx = np.array([v[0] for v in vals], dtype=float)
        cr = np.array([v[1] for v in vals], dtype=float)
        n = len(vals)
        out.append({
            'condition': cond,
            'env_steps': env_steps,
            'max_x_mean': float(mx.mean()),
            'max_x_std': float(mx.std(ddof=1)) if n > 1 else 0.0,
            'completion_mean': float(cr.mean()),
            'completion_std': float(cr.std(ddof=1)) if n > 1 else 0.0,
            'n_seeds': n,
            'n_episodes': n_episodes[(cond, env_steps)],
        })
    return out


def write_summary_csv(path: Path, summary_rows: list[dict]) -> None:
    fields = ['condition', 'env_steps', 'max_x_mean', 'max_x_std',
              'completion_mean', 'completion_std', 'n_seeds', 'n_episodes']
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in summary_rows:
            w.writerow(row)


def write_heldout_tex(path: Path, summary_rows: list[dict]) -> None:
    """Booktabs table from summary.csv (overwrites report/tables/heldout.tex)."""
    lines = [
        r'% Generated by scripts/eval_heldout.py — do not edit by hand.',
        r'\begin{tabular}{@{}l r c c r r@{}}',
        r'\toprule',
        r'Condition & env steps & 2-1 max\_x & 2-1 completion & $n_{\mathrm{seeds}}$ & $n_{\mathrm{episodes}}$ \\',
        r'\midrule',
    ]
    for r in summary_rows:
        cond = str(r['condition']).replace('_', r'\_')
        env = r['env_steps'] if r['env_steps'] != '' else '--'
        mx = f"{r['max_x_mean']:.1f} $\\pm$ {r['max_x_std']:.1f}"
        cr = f"{100 * r['completion_mean']:.1f}\\% $\\pm$ {100 * r['completion_std']:.1f}"
        lines.append(
            f"{cond} & {env} & {mx} & {cr} & {r['n_seeds']} & {r['n_episodes']} \\\\")
    lines += [
        r'\bottomrule',
        r'\end{tabular}',
        '',
        r'\smallskip\small\textit{Note.} Mean $\pm$ std over seeds (ddof = 1) of per-seed means over '
        r'$K$ episodes; source \texttt{results/heldout/summary.csv}.',
        '',
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines))


def run_task(condition: str, seed: int, *, stage: str, episodes: int, runs_root: Path,
             out_csv: Path, max_checkpoints: int | None, device: str) -> list[dict]:
    if condition == 'random':
        rows = evaluate_random(stage, episodes)
        write_csv(out_csv, rows)
        return rows
    if condition not in CONDITIONS:
        raise SystemExit(f'unknown condition {condition!r}; choose from {list(CONDITIONS)} or random')
    ckpts = list_checkpoints(runs_root, condition, seed)
    if max_checkpoints is not None:
        ckpts = ckpts[:max_checkpoints]
    if not ckpts:
        print(f'skip {condition}/{seed}: no checkpoints under {runs_root}', flush=True)
        return []
    rows = []
    for ckpt in ckpts:
        print(f'eval {condition} seed={seed} {ckpt.name} stage={stage}', flush=True)
        part = evaluate(ckpt, lambda p, d=device: load_submission_policy(p, device=d),
                        stage, episodes, noop_count, condition=condition, seed=seed)
        write_csv(out_csv, part)
        rows.extend(part)
    return rows


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs-root', type=Path, default=Path(
        __import__('os').environ.get('HELDOUT_RUNS_ROOT', str(DEFAULT_RUNS_ROOT))))
    p.add_argument('--stage', default='2-1', help='use 1-1 for dry runs; 2-1 only after submission fixed')
    p.add_argument('--episodes', type=int, default=K_DEFAULT)
    p.add_argument('--condition', choices=[*CONDITIONS, 'random'])
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--array-index', type=int, help='index into --print-tasks list')
    p.add_argument('--print-tasks', action='store_true')
    p.add_argument('--max-checkpoints', type=int, help='cap checkpoints (dry run)')
    p.add_argument('--out-dir', type=Path, default=REPO_ROOT / 'results' / 'heldout')
    p.add_argument('--device', default='cpu')
    p.add_argument('--summarize', type=Path, help='build summary.csv + heldout.tex from this CSV')
    return p.parse_args()


def main() -> None:
    args = parse_args()
    tasks = array_tasks()
    if args.print_tasks:
        for i, (c, s) in enumerate(tasks):
            print(i, c, s)
        return
    if args.summarize:
        rows = read_csv_rows(args.summarize)
        summary_rows = summarize(rows)
        out_dir = args.out_dir
        write_summary_csv(out_dir / 'summary.csv', summary_rows)
        write_heldout_tex(REPO_ROOT / 'report' / 'tables' / 'heldout.tex', summary_rows)
        print(f'wrote {out_dir / "summary.csv"} and report/tables/heldout.tex ({len(summary_rows)} rows)')
        return
    if args.array_index is not None:
        condition, seed = tasks[args.array_index]
    else:
        if args.condition is None:
            raise SystemExit('pass --condition/--seed or --array-index')
        condition, seed = args.condition, args.seed
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / ('heldout_2-1.csv' if args.stage == '2-1' else f'heldout_{args.stage}.csv')
    rows = run_task(condition, seed, stage=args.stage, episodes=args.episodes, runs_root=args.runs_root,
                    out_csv=out_csv, max_checkpoints=args.max_checkpoints, device=args.device)
    print(f'wrote {len(rows)} rows -> {out_csv}', flush=True)


if __name__ == '__main__':
    main()

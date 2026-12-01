"""Analysis of the step-03a PQN smoke runs (LayerNorm on/off x reward scale) against the DDQN reference.

Why: step 03b tests the pre-registered LayerNorm criterion (PROJECT_LOG step03b). Reads only the CSV
logs and checkpoints, so it is cheap to re-run while the DDQN reference is still training (its
partial episodes.csv and newest snapshot are used). Greedy checks start at 1-1 on the guarded env.

Run (CPU node): source scripts/env.sh && python scripts/analyse_pqn_smoke.py
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from agent import ACTIONS, GreedyPolicy, load_agent  # starter
from mario_env import make_env, run_game
from src.pqn import load_checkpoint
from src.runinfo import REPO_ROOT
from src.vec_env import HeldOutGuard, LifeInfo

OUT = REPO_ROOT / 'results' / 'smoke'
WINDOW = 20_000          # env steps per bin for the rolling max_x / clear share
MIN_EPISODES = 5        # windows with fewer episodes are not plotted
LAST = 100_000           # "end of training" = the last 100k env steps a run reached
BOUND, BOUND_STAGES = 1_200, 3_200  # r_max / (1 - gamma); + 4 stage bonuses (PROJECT_LOG step03a)
COLORS = {'ln_on_rs15': '#257de0', 'ln_off_rs15': '#f47230', 'ln_on_rs1': '#2a9d5c', 'ln_off_rs1': '#a33ea1',
          'ddqn_ref': '#555555', 'v1_reuse': '#d62728', 'v2_gamma': '#e0a100', 'v3_eps': '#17a2b8',  # 06b: diag
          'mario_ln_on': '#257de0', 'mario_ln_off': '#f47230',      # 07b: pqn_mario (clipping on)
          'stress_ln_on': '#2a9d5c', 'stress_ln_off': '#a33ea1'}    # 07b: pqn_stress (clipping off)


def read_csv(path: Path) -> dict[str, np.ndarray]:
    rows = list(csv.DictReader(open(path)))
    return {k: np.array([r[k] for r in rows], dtype=float if k not in ('furthest_stage', 'end') else object)
            for k in rows[0]}


def load_runs(experiments=('pqn_smoke',), ddqn_seeds=(0,), prefixed=()) -> dict[str, dict]:
    """PQN runs under runs/<experiment>/<name>/<seed>, then the plain-DDQN runs runs/ddqn_ref/<seed>.
    Experiments in `prefixed` get their short name in front of the run name (pqn_mario/ln_on -> mario_ln_on),
    because pqn_mario and pqn_stress use the same run names."""
    runs = {}
    for exp in experiments:
        for run_dir in sorted((REPO_ROOT / 'runs' / exp).glob('*/[0-9]')):
            name, seed = run_dir.parent.name, run_dir.name
            if exp in prefixed:
                name = f"{exp.removeprefix('pqn_')}_{name}"
            upd = read_csv(run_dir / 'updates.csv')
            scale = json.load(open(run_dir / 'summary.json'))['config']['reward_scale']
            upd['td_loss_raw'] = upd['td_loss'] / scale ** 2  # the loss is squared, so raw = scaled / scale^2
            runs[f'{name}/{seed}'] = {'name': name, 'seed': int(seed), 'updates': upd,
                                      'episodes': read_csv(run_dir / 'episodes.csv'), 'dir': run_dir}
    for seed in ddqn_seeds:
        ddqn = REPO_ROOT / 'runs' / 'ddqn_ref' / str(seed)
        if (ddqn / 'episodes.csv').exists():
            runs[f'ddqn_ref/{seed}'] = {'name': 'ddqn_ref', 'seed': seed, 'updates': None,
                                        'episodes': read_csv(ddqn / 'episodes.csv'), 'dir': ddqn}
    return runs


def windowed(ep: dict, key: str) -> tuple[np.ndarray, np.ndarray]:
    """Mean of ep[key] over episodes ending in each WINDOW of env steps -> (window centres, means)."""
    w = (ep['env_steps'] // WINDOW).astype(int)
    idx, counts = np.unique(w, return_counts=True)
    idx = idx[counts >= MIN_EPISODES]  # the last window holds the few episodes logged past 1M (512-step rollouts)
    return (idx + 0.5) * WINDOW, np.array([ep[key][w == i].mean() for i in idx])


def style(run: dict) -> dict:
    return {'color': COLORS[run['name']], 'linestyle': '-' if run['seed'] == 0 else '--', 'linewidth': 1.5,
            'label': f"{run['name']} seed {run['seed']}"}


def plot_updates(runs: dict, tag: str = '') -> None:
    pqn = [r for r in runs.values() if r['updates'] is not None]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for r in pqn:
        ax.plot(r['updates']['env_steps'], r['updates']['q_abs_max_raw'], **style(r))
    for y, label in ((BOUND, 'r_max/(1-γ) = 1,200'), (BOUND_STAGES, '+ 4 stage bonuses = 3,200')):
        ax.axhline(y, color='gray', linestyle=':', linewidth=1.2)
        ax.text(0, y * 1.05, label, fontsize=8, color='gray')
    ax.set(yscale='log', xlabel='env steps (summed over 16 envs)', ylabel='max |Q| in a minibatch, raw reward units')
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / f'pqn{tag}_q_abs_max.png', dpi=120)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for r in pqn:
        axes[0].plot(r['updates']['env_steps'], r['updates']['td_loss_raw'], alpha=0.8, **style(r))
        axes[1].plot(r['updates']['env_steps'], r['updates']['grad_norm'], alpha=0.8, **style(r))
    axes[0].set(yscale='log', xlabel='env steps', ylabel='TD loss, raw units (loss / reward_scale²)')
    axes[1].set(yscale='log', xlabel='env steps', ylabel='gradient norm before clipping (clip = 10 if on)')
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / f'pqn{tag}_td_loss_grad_norm.png', dpi=120)
    plt.close(fig)


def plot_episodes(runs: dict, tag: str = '') -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for r in runs.values():
        ep = r['episodes']
        ep['cleared_1_1'] = (ep['stages_cleared'] >= 1).astype(float)
        for ax, key in zip(axes, ('max_x', 'cleared_1_1')):
            ax.plot(*windowed(ep, key), **style(r))
    axes[0].set(xlabel='env steps', ylabel=f'mean max_x per {WINDOW // 1000}k-step window')
    axes[1].set(xlabel='env steps', ylabel='share of episodes that clear 1-1')
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / f'pqn{tag}_max_x_vs_ddqn.png', dpi=120)
    plt.close(fig)


class PQNGreedy:
    """Starter policy interface (reset/act) over a PQN network; previous action starts at 0 (NOOP)."""

    def __init__(self, agent):
        self.agent, self.prev = agent, 0

    def reset(self):
        self.prev = 0

    @torch.no_grad()
    def act(self, obs):
        q = self.agent.net(torch.as_tensor(obs[None]), torch.tensor([self.prev]))
        self.prev = int(q.argmax(1))
        return self.prev


def greedy_check(run: dict) -> dict:
    """One greedy game from 1-1 (deterministic emulator, so one game is the whole answer), 2-1 guard on."""
    ckpts = sorted((run['dir'] / 'checkpoints').glob('*.pt'))
    final = next((c for c in ckpts if c.name == 'final.pt'), ckpts[-1] if ckpts else None)
    if final is None:
        return {'checkpoint': None}
    policy = PQNGreedy(load_checkpoint(final)) if run['updates'] is not None else GreedyPolicy(*load_agent(final))
    env = HeldOutGuard(LifeInfo(make_env(start='1-1', actions=ACTIONS, shaped=False)))  # as play_game, + guard
    try:
        result = run_game(env, policy, ACTIONS)
    finally:
        env.close()
    return {'checkpoint': final.name, **{k: result[k] for k in ('stages_cleared', 'last_stage', 'max_x', 'steps')}}


def summary_rows(runs: dict) -> list[dict]:
    rows = []
    for key, r in runs.items():
        ep, end = r['episodes'], r['episodes']['env_steps'].max()
        last = ep['env_steps'] > end - LAST
        cleared = ep['env_steps'][ep['stages_cleared'] >= 1]
        row = {'run': key, 'env steps reached': int(end), 'episodes (last 100k)': int(last.sum()),
               'mean max_x (last 100k)': round(ep['max_x'][last].mean(), 1),
               'share clearing 1-1 (last 100k)': round(ep['stages_cleared'][last].astype(bool).mean(), 3),
               'first 1-1 clear at env step': int(cleared.min()) if len(cleared) else None}
        if r['updates'] is not None:
            u = r['updates']
            lu = u['env_steps'] > u['env_steps'].max() - LAST
            row |= {'max |Q| raw (last 100k)': round(u['q_abs_max_raw'][lu].max(), 1),
                    'TD loss raw (mean, last 100k)': round(u['td_loss_raw'][lu].mean(), 2)}
        rows.append(row | {f'greedy {k}': v for k, v in greedy_check(r).items()})
    return rows


def main() -> None:
    runs = load_runs()
    plot_updates(runs)
    plot_episodes(runs)
    rows = summary_rows(runs)
    cols = list(dict.fromkeys(k for row in rows for k in row))
    table = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    table += ['| ' + ' | '.join(str(row.get(c, '—')) for c in cols) + ' |' for row in rows]
    (OUT / 'pqn_smoke_table.md').write_text('\n'.join(table) + '\n')
    print('\n'.join(table))


if __name__ == '__main__':
    main()

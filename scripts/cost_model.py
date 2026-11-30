"""Cost model: how many env steps (B) per run can each paper afford on Ibex? (step02b)

Why: we must pick one paper and a step budget B before training anything. Each paper's training
speed is built from our step01/02a measurements plus the paper's update schedule. A schedule of
15 runs on P parallel GPU jobs then gives the wall time (makespan) for each B.
Pure arithmetic on result files (numpy only, no torch): it runs anywhere, even a login node.

Run: source scripts/env.sh && python scripts/cost_model.py
"""
import csv
import json
from dataclasses import dataclass

import numpy as np

from src.runinfo import REPO_ROOT

SMOKE = REPO_ROOT / 'results' / 'smoke'
HAND_WRITTEN = '## What dominates each paper\'s cost (hand-written)'


@dataclass(frozen=True)
class CostConfig:
    # PQN Table 5 (Atari) at 16 envs: 2 epochs x 4 minibatches of 128 per 16 x 32 = 512 transitions
    pqn_num_steps: int = 32
    pqn_epochs: int = 2
    pqn_minibatches: int = 4
    # DRND: K and N from Table 6; rollout length and minibatch count from the authors' online/config.conf
    drnd_num_steps: int = 256
    drnd_epochs: int = 4      # K
    drnd_minibatches: int = 4
    drnd_num_targets: int = 10  # N (the authors' code defaults to 5; the paper's 10 is the costlier)
    # Explore-Go: K ~ 0.4 x episode limit (App. F: K=8 for 20, K=200 for 525); no timeout here -> p95 length
    eg_k_fraction: float = 0.4
    # Schedule: (baseline + method + ablation + 2 variations) x 3 seeds, one run per 1-GPU job
    num_conditions: int = 5
    seeds: int = 3
    queue_wait_h: float = 0.5  # measured 14 and 31 min (step01b, step02a)
    makespan_fraction: float = 0.7
    budgets: tuple = (0.5e6, 1e6, 2e6, 5e6, 10e6)
    parallel_jobs: tuple = (3, 6, 12)
    hours: tuple = (24, 48, 72)


def load_measurements() -> dict:
    """Step01b/02a results -> seconds per env step (t_env1, t_env16, t_ddqn), learner ms, episode lengths."""
    env = {int(r['num_envs']): float(r['steps_per_s'])
           for r in csv.DictReader(open(SMOKE / 'env_throughput_cpus16.csv'))}  # A100 node, EPYC 7713P
    rows = list(csv.DictReader(open(SMOKE / 'learner_times.csv')))
    stats = json.load(open(SMOKE / 'reward_stats_cpus16.json'))['episode_length']
    return {'t_env1': 1 / env[1], 't_env16': 1 / env[16],
            't_ddqn': 1 / json.load(open(SMOKE / 'ddqn_bench.json'))['steps_per_s'],
            'update_ms': {int(r['batch']): float(r['median_ms']) for r in rows if r['what'] == 'adam_update'},
            'targets10_ms_1024': next(float(r['median_ms']) for r in rows if r['what'] == '10_target_forwards'),
            'ep_len': stats}


def pqn_breakdown(m: dict, c: CostConfig) -> dict:
    """Seconds per env step, by part. Acting uses a batch-32 *update* time: an upper bound for a forward."""
    rollout = 16 * c.pqn_num_steps
    return {'env (16 envs)': m['t_env16'],
            'act: Q forward per vector step': m['update_ms'][32] / 1e3 / 16,
            'learn: 8 updates of 128 per 512': c.pqn_epochs * c.pqn_minibatches * m['update_ms'][128] / 1e3 / rollout}


def drnd_breakdown(m: dict, c: CostConfig) -> dict:
    """Seconds per env step. Minibatch = 16 x 256 / 4 = 1024, so batch-1024 timings apply directly."""
    t_targets = m['targets10_ms_1024'] / 1e3 / 1024 * c.drnd_num_targets / 10  # per sample, all N targets
    t_update = m['update_ms'][1024] / 1e3 / 1024                                 # per sample
    return {'env (16 envs)': m['t_env16'],
            'act: policy/value forward per vector step': m['update_ms'][32] / 1e3 / 16,
            # Algorithm 1 l.11-12: intrinsic reward = N target forwards + 1 predictor forward per sample
            'intrinsic reward (once per rollout)': t_targets * (1 + 1 / c.drnd_num_targets),
            # Algorithm 1 l.21-24, per epoch: PPO update + predictor update (Eq. 3), and the authors' code
            # re-runs all N targets in every minibatch (agents.py train_model)
            'learn: K x (PPO + predictor update + N targets)': c.drnd_epochs * (2 * t_update + t_targets)}


def exploration_fraction(m: dict, c: CostConfig) -> dict:
    """Explore-Go Algorithm 1 with random-play episode lengths L (step01b): k ~ Uniform{0..K}.

    Exploration steps per episode = E[min(k, L)]: an episode can die or be stall-killed before k.
    P(L > t) is interpolated from the measured percentiles.
    """
    q = m['ep_len']
    probs = np.array([0, 5, 25, 50, 75, 95, 100]) / 100
    lengths = np.array([q[f'p{int(100 * p)}'] for p in probs])
    K = round(c.eg_k_fraction * q['p95'])
    survival = 1 - np.interp(np.arange(K + 1), lengths, probs)  # P(L > t), t = 0..K
    explore_steps = np.mean([survival[:k].sum() for k in range(K + 1)])
    ended_early = np.mean([1 - survival[k] for k in range(K + 1)])  # P(L <= k)
    return {'K': K, 'explore_steps_per_episode': explore_steps, 'mean_episode_length': q['mean'],
            'f': explore_steps / q['mean'], 'episodes_ending_in_exploration': ended_early}


def explore_go_seconds(m: dict, f: float) -> dict:
    """Seconds per counted env step. Exploration steps only step the env (1 env, no learning)."""
    return {'counted in B (ours)': f * m['t_env1'] + (1 - f) * m['t_ddqn'],
            'not counted (paper)': m['t_ddqn'] + f / (1 - f) * m['t_env1']}


def makespan_h(run_hours: list, P: int, wait_h: float) -> float:
    """Runs in batches of P jobs, longest first; each batch waits in the queue, then lasts as its slowest run."""
    runs = sorted(run_hours, reverse=True)
    return sum(wait_h + max(runs[i:i + P]) for i in range(0, len(runs), P))


def run_hours(B: float, s_method: float, m: dict, c: CostConfig) -> list:
    """3 baseline runs (DDQN) + 12 method/ablation/variation runs, all assumed to cost like the method."""
    return [B * m['t_ddqn'] / 3600] * c.seeds + [B * s_method / 3600] * (c.num_conditions - 1) * c.seeds


def largest_budget(s_method: float, P: int, H: float, m: dict, c: CostConfig) -> tuple:
    """(largest B in the sweep with makespan <= 0.7 H or None, exact B*). Makespan is linear in B."""
    fits = [B for B in c.budgets if makespan_h(run_hours(B, s_method, m, c), P, c.queue_wait_h)
            <= c.makespan_fraction * H]
    n_batches = -(-c.num_conditions * c.seeds // P)
    hours_per_step = makespan_h(run_hours(1.0, s_method, m, c), P, 0.0)
    exact = (c.makespan_fraction * H - n_batches * c.queue_wait_h) / hours_per_step
    return (max(fits) if fits else None), max(exact, 0.0)


def assumptions(m: dict, c: CostConfig, eg: dict) -> list:
    """(quantity, value, source) rows for the assumptions table."""
    u = m['update_ms']
    return [
        ('env rate, 16 envs (A100 node, EPYC 7713P)', f'{1 / m["t_env16"]:,.0f} steps/s', 'measured, step01b job 56770543'),
        ('env rate, 1 env (same node)', f'{1 / m["t_env1"]:,.0f} steps/s', 'measured, step01b job 56770543'),
        ('DDQN baseline (starter train_agent)', f'{1 / m["t_ddqn"]:,.1f} steps/s', 'measured, step02a job 56771672'),
        ('Adam update, batch 32 / 128 / 1024', f'{u[32]} / {u[128]} / {u[1024]} ms', 'measured, step02a'),
        ('10 target forwards, batch 1024', f'{m["targets10_ms_1024"]} ms', 'measured, step02a'),
        ('action-selection forward (batch 16)', 'batch-32 update time (upper bound)', 'estimate'),
        ('PQN: 16 envs x 32 steps, 2 epochs x 4 minibatches of 128', '1 gradient step / 64 env steps',
         'paper Table 5 (128 envs, 32 minibatches) + Fig. 10 caption'),
        ('DRND: K epochs, N targets', f'K = {c.drnd_epochs}, N = {c.drnd_num_targets}', 'paper Table 6, Algorithm 1'),
        ('DRND: rollout length, minibatches', f'{c.drnd_num_steps}, {c.drnd_minibatches} (minibatch 1024 at 16 envs)',
         "authors' code, online/config.conf (NumStep, MiniBatch), commit e1ea983"),
        ('DRND: targets re-run in every minibatch; one Adam step for PPO + predictor', 'modelled as 2 updates',
         "authors' code, online/agents.py train_model"),
        ('DRND: intrinsic reward computed once per rollout, batch 1024', 'same values (predictor fixed)',
         "estimate; the authors' code calls it every vector step"),
        ('Explore-Go: K', f'{eg["K"]} = {c.eg_k_fraction} x p95 episode length', 'paper App. F ratio; lengths measured (step01b)'),
        ('Explore-Go: episode lengths under the agent', 'random-play lengths', 'estimate (measured, random policy)'),
        ('ablation and 2 variations cost like the method', '12 of 15 runs', 'estimate'),
        ('queue wait per batch of jobs', f'{c.queue_wait_h} h', 'measured: 14 and 31 min'),
    ]


def baseline_share(s_method: float, P: int, m: dict, c: CostConfig) -> float:
    """Fraction of the B-dependent makespan spent in batches that contain a baseline run."""
    runs = sorted([(h, i < c.seeds) for i, h in enumerate(run_hours(1.0, s_method, m, c))], reverse=True)
    batches = [runs[i:i + P] for i in range(0, len(runs), P)]
    per_batch = [(max(h for h, _ in b), any(is_base for _, is_base in b)) for b in batches]
    return sum(h for h, base in per_batch if base) / sum(h for h, _ in per_batch)


def fmt_steps(B: float | None) -> str:
    return '—' if B is None else f'{B / 1e6:g}M'


def write_table(m: dict, c: CostConfig, papers: dict, eg: dict) -> str:
    lines = ['# Cost table (step02b, generated by scripts/cost_model.py)', '', '## Assumptions', '',
             '| quantity | value | source |', '|---|---|---|']
    lines += [f'| {q} | {v} | {src} |' for q, v, src in assumptions(m, c, eg)]
    lines += ['', '## Training speed', '', '| run type | ms per env step | steps/s | x DDQN |', '|---|---|---|---|']
    for name, s in papers.items():
        lines.append(f'| {name} | {1e3 * s:.3f} | {1 / s:,.0f} | {m["t_ddqn"] / s:.2f} |')
    lines += ['', f'Explore-Go: K = {eg["K"]}, exploration = {eg["explore_steps_per_episode"]:.1f} of '
              f'{eg["mean_episode_length"]:.0f} steps per episode (f = {eg["f"]:.3f}); '
              f'{100 * eg["episodes_ending_in_exploration"]:.1f}% of episodes end during exploration.', '',
              f'## Largest B with makespan <= {c.makespan_fraction} H (sweep value / exact B*)', '',
              '| paper | P | ' + ' | '.join(f'H={H} h' for H in c.hours) + ' | baseline share |',
              '|---|---|' + '---|' * (len(c.hours) + 1)]
    for name, s in papers.items():
        if name.startswith('DDQN'):
            continue
        for P in c.parallel_jobs:
            cells = [largest_budget(s, P, H, m, c) for H in c.hours]
            lines.append(f'| {name} | {P} | ' + ' | '.join(f'{fmt_steps(b)} / {x / 1e6:.2f}M' for b, x in cells)
                         + f' | {100 * baseline_share(s, P, m, c):.0f}% |')
    return '\n'.join(lines) + '\n'


def main() -> None:
    c, m = CostConfig(), load_measurements()
    eg = exploration_fraction(m, c)
    parts = {'PQN': pqn_breakdown(m, c), 'DRND': drnd_breakdown(m, c)}
    for name, b in parts.items():
        print(name, {k: f'{1e3 * v:.4f} ms' for k, v in b.items()})
    papers = {'DDQN baseline (measured)': m['t_ddqn'], 'PQN': sum(parts['PQN'].values()),
              'DRND': sum(parts['DRND'].values())}
    papers.update({f'Explore-Go, {k}': v for k, v in explore_go_seconds(m, eg['f']).items()})
    table = write_table(m, c, papers, eg)
    out = SMOKE / 'cost_table.md'
    old = out.read_text() if out.exists() else ''
    keep = old[old.index(HAND_WRITTEN):] if HAND_WRITTEN in old else ''  # interpretation, edited by hand
    out.write_text(table + ('\n' + keep if keep else ''))
    print(table)


if __name__ == '__main__':
    main()

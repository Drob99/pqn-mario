"""Analysis of the step-06a overnight runs: PQN diagnostic, Explore-Go on V = 3-1, measured cost (step 06b).

Why: step 06b applies the two criteria pre-registered in PROJECT_LOG (step06b) and recomputes the
cost table from the speeds the real runs reached, which is what the paper and budget choice needs.
Reads only logs, checkpoints and results/smoke/eval_validation.json; CPU only (greedy checks ~2 min).

Run (CPU node): source scripts/env.sh && python scripts/analyse_overnight.py
"""
import json
from dataclasses import dataclass

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.analyse_pqn_smoke import OUT, load_runs, plot_episodes, plot_updates, read_csv, summary_rows
from scripts.cost_model import CostConfig, largest_budget, load_measurements, makespan_h, run_hours
from src.runinfo import REPO_ROOT


@dataclass(frozen=True)
class Criteria:  # PROJECT_LOG step06b, fixed before this script was written
    window: tuple = (300_000, 400_000)  # env steps for the 1-1 clear share
    first_clear_before: int = 500_000
    share_fraction: float = 0.5          # of the plain-DDQN share in the same window
    stall_agent_steps: int = 15          # "stall kill within the first 15 agent steps" (06a artifact)
    P: int = 6                           # parallel GPU jobs and hours for the decision table
    H: int = 48


def clear_stats(ep: dict, c: Criteria) -> dict:
    """First 1-1 clear (env steps at the end of that episode) and the clear share inside c.window."""
    cleared = ep['stages_cleared'] >= 1
    inside = (ep['env_steps'] > c.window[0]) & (ep['env_steps'] <= c.window[1])
    return {'first_clear': int(ep['env_steps'][cleared].min()) if cleared.any() else None,
            'share_window': round(float(cleared[inside].mean()), 3), 'episodes_window': int(inside.sum())}


def pqn_criterion(runs: dict, c: Criteria) -> tuple[dict, dict]:
    """Per-run clear stats and, per PQN variant, the verdict in both readings of 'the DDQN share'."""
    stats = {k: clear_stats(r['episodes'], c) for k, r in runs.items()}
    ddqn = {k: s['share_window'] for k, s in stats.items() if k.startswith('ddqn_ref/')}
    verdicts = {}
    for name in sorted({r['name'] for r in runs.values() if r['updates'] is not None}):
        seeds = [stats[k] for k, r in runs.items() if r['name'] == name]
        early = all(s['first_clear'] is not None and s['first_clear'] < c.first_clear_before for s in seeds)
        share_each = all(s['share_window'] >= c.share_fraction * max(ddqn.values()) for s in seeds)
        share_ref = all(s['share_window'] >= c.share_fraction * ddqn['ddqn_ref/0'] for s in seeds)
        verdicts[name] = {'first_clear_before_500k_both_seeds': early, 'share_vs_each_ddqn_seed': share_each,
                          'share_vs_reference_seed0': share_ref, 'closes_gap': early and share_each,
                          'closes_gap_reference_reading': early and share_ref}
    return stats, verdicts


def eval_criterion(results: dict) -> dict:
    """Explore-Go 'generalisation effect' on 3-1: lower EG seed mean > higher plain-DDQN seed mean."""
    eg = [r['3-1']['max_x_mean'] for k, r in results.items() if k.startswith('ddqn_explore_go/')]
    base = [r['3-1']['max_x_mean'] for k, r in results.items() if k.startswith('ddqn/')]
    effect = len(eg) == 2 and len(base) == 2 and min(eg) > max(base)
    return {'eg_lower': min(eg), 'ddqn_higher': max(base), 'generalisation_effect': effect,
            'verdict': 'generalisation effect' if effect else 'not separable at 2 seeds'}


def early_stall_share(episodes: dict, c: Criteria) -> dict:
    """Share of agent episodes ended by the stall kill within their first c.stall_agent_steps agent steps."""
    early = (episodes['end'] == 'stall_kill') & (episodes['length'] <= c.stall_agent_steps)
    return {'episodes': len(early), 'early_stall_kills': int(early.sum()), 'share': round(float(early.mean()), 4)}


def measured_speeds() -> dict:
    """steps/s from every run's summary.json, grouped by what a run costs per env step."""
    def speeds(pattern: str) -> list:
        return [json.load(open(p))['steps_per_s'] for p in sorted((REPO_ROOT / 'runs').glob(pattern))]
    return {'DDQN (plain)': speeds('ddqn_ref/[0-9]/summary.json'),
            # Table-5 schedule (2 epochs): the six smoke runs and the diag runs that keep it (v2, v3)
            'PQN (2 epochs)': speeds('pqn_smoke/*/[0-9]/summary.json') + speeds('pqn_diag/v[23]_*/[0-9]/summary.json'),
            'PQN (8 epochs, v1)': speeds('pqn_diag/v1_reuse/[0-9]/summary.json'),
            'DDQN + Explore-Go (counted)': speeds('ddqn_explore_go/[0-9]/summary.json')}


def measured_cost(c: Criteria) -> dict:
    """Largest B per paper from the SLOWEST measured run of each kind (a batch lasts as long as its slowest
    run). DRND was never trained, so it keeps the step02b model, scaled by PQN's measured / modelled speed
    (both are dominated by the 16-env emulator)."""
    cc, m = CostConfig(), load_measurements()
    sp = measured_speeds()
    m['t_ddqn'] = 1 / min(sp['DDQN (plain)'])  # the 3 baseline runs in every schedule
    pqn_modelled, drnd_modelled = 1 / 0.558e-3, 1 / 0.649e-3  # step02b cost_table.md
    rates = {k: min(v) for k, v in sp.items() if k != 'DDQN (plain)'}
    rates['DRND (not measured: model x PQN measured/modelled)'] = drnd_modelled * min(sp['PQN (2 epochs)']) / pqn_modelled
    out = {'speeds': sp, 'baseline_steps_per_s': 1 / m['t_ddqn'], 'papers': {}}
    for name, rate in rates.items():
        B, exact = largest_budget(1 / rate, c.P, c.H, m, cc)
        grid = {f'P={P},H={H}': round(largest_budget(1 / rate, P, H, m, cc)[1] / 1e6, 2)
                for P in cc.parallel_jobs for H in cc.hours}
        span = makespan_h(run_hours(B, 1 / rate, m, cc), c.P, cc.queue_wait_h) if B else None
        out['papers'][name] = {'steps_per_s': round(rate, 1), 'B_sweep': B, 'B_exact': round(exact),
                               'makespan_h_at_B_sweep': round(span, 1) if span else None, 'B_exact_M_grid': grid}
    return out


def plot_eval(results: dict) -> None:
    """Every evaluation episode's max_x, one column per checkpoint, one panel per stage."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    keys = list(results)
    for ax, stage in zip(axes, ('3-1', '1-1')):
        for i, k in enumerate(keys):
            x = np.array(results[k][stage]['max_x'])
            color = '#257de0' if k.startswith('ddqn_explore_go') else '#555555'
            ax.scatter(i + np.linspace(-0.15, 0.15, len(x)), x, s=14, color=color, alpha=0.7)
            ax.plot([i - 0.3, i + 0.3], [x.mean()] * 2, color=color, linewidth=2)
        ax.set_xticks(range(len(keys)), [k.replace('ddqn_explore_go', 'DDQN+EG').replace('ddqn', 'DDQN')
                                         for k in keys])
        ax.set(title=f'{stage}: max_x per episode (bar = mean), ε = 0.05', ylabel='max_x')
    fig.tight_layout()
    fig.savefig(OUT / 'eval_validation.png', dpi=120)
    plt.close(fig)


def markdown_table(rows: list[dict]) -> str:
    cols = list(dict.fromkeys(k for row in rows for k in row))
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    return '\n'.join(lines + ['| ' + ' | '.join(str(r.get(k, '—')) for k in cols) + ' |' for r in rows])


def main() -> None:
    c = Criteria()
    runs = load_runs(('pqn_smoke', 'pqn_diag'), ddqn_seeds=(0, 1))
    runs = {k: r for k, r in runs.items() if r['name'] in ('ln_on_rs15', 'v1_reuse', 'v2_gamma', 'v3_eps',
                                                             'ddqn_ref')}  # the diag base and its variants
    plot_updates(runs, tag='_diag')
    plot_episodes(runs, tag='_diag')
    stats, pqn_verdicts = pqn_criterion(runs, c)
    rows = [row | stats[row['run']] for row in summary_rows(runs)]
    evaluation = json.load(open(OUT / 'eval_validation.json'))['results']
    plot_eval(evaluation)
    eval_rows = [{'checkpoint': k, 'stage': s, **{f: v for f, v in r.items() if f != 'max_x'}}
                 for k, res in evaluation.items() for s, r in res.items()]
    stalls = {k: early_stall_share(read_csv(REPO_ROOT / 'runs' / k / 'episodes.csv'), c)
              for k in ('ddqn_explore_go/0', 'ddqn_explore_go/1', 'ddqn_ref/0', 'ddqn_ref/1')}
    out = {'criteria': c.__dict__, 'pqn_runs': rows, 'pqn_verdicts': pqn_verdicts, 'eval': eval_rows,
           'eval_verdict': eval_criterion(evaluation), 'early_stall_kills': stalls, 'cost': measured_cost(c)}
    (OUT / 'overnight.json').write_text(json.dumps(out, indent=1, default=str))
    tables = ['# Overnight runs (step06b, generated by scripts/analyse_overnight.py)', '',
              '## PQN diag runs vs the smoke base and plain DDQN', '', markdown_table(rows), '',
              '## Validation evaluation (20 episodes, ε = 0.05)', '', markdown_table(eval_rows), '',
              '## Early stall kills', '', markdown_table([{'run': k, **v} for k, v in stalls.items()]), '',
              f'## Measured cost (P = {c.P}, H = {c.H})', '',
              markdown_table([{'paper': k, **{f: v for f, v in p.items() if f != 'B_exact_M_grid'}}
                              for k, p in out['cost']['papers'].items()])]
    (OUT / 'overnight.md').write_text('\n'.join(tables) + '\n')
    print('\n'.join(tables))
    print(json.dumps({'pqn': pqn_verdicts, 'eval': out['eval_verdict']}, indent=1))


if __name__ == '__main__':
    main()

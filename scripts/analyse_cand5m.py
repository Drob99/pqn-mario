"""Final 5M runs (cand5m): the LayerNorm ablation verdict, on the criterion amended in step07c-amend (22e0d06).

Why a new script: the old tools use the last 100k and max_x; the amended criterion needs the last 500k and
stages cleared. Re-run once DDQN (56840882) finishes: a run is used only once it reaches 5M (DDQN has no updates.csv).

Run (CPU node): source scripts/env.sh && python scripts/analyse_cand5m.py
"""
import json

import numpy as np

from scripts.analyse_overnight import markdown_table
from scripts.analyse_pqn_smoke import BOUND_STAGES, OUT, plt, read_csv  # importing it sets the Agg backend
from src.runinfo import REPO_ROOT

TOTAL, LAST, WINDOW, SEEDS = 5_000_000, 500_000, 100_000, (0, 1, 2)
ON, OFF, BASE = 'method: PQN LN-on', 'ablation: PQN LN-off', 'baseline: DDQN'
RUNS = {ON: 'cand5m_pqn/ln_on', OFF: 'cand5m_pqn/ln_off', BASE: 'cand5m_ddqn'}
COLORS = {ON: '#257de0', OFF: '#f47230', BASE: '#6b6b6b'}


def load(path) -> dict | None:
    """One run, or None until it has a summary.json with >= TOTAL env steps (the run finished)."""
    summary = json.load(open(path / 'summary.json')) if (path / 'summary.json').exists() else None
    if summary is None or summary['total_env_steps'] < TOTAL:
        return None
    upd = read_csv(path / 'updates.csv') if (path / 'updates.csv').exists() else None
    return {'episodes': read_csv(path / 'episodes.csv'), 'updates': upd, 'summary': summary}


def per_window(ep: dict, values: np.ndarray) -> np.ndarray:
    """Mean of `values` over episodes ending in each 100k window k = 0..49 (episodes just past 5M go to the last)."""
    k = np.minimum(ep['env_steps'] // WINDOW, TOTAL // WINDOW - 1).astype(int)
    return np.array([values[k == i].mean() for i in range(TOTAL // WINDOW)])


def facts(run: dict) -> dict:
    ep, u, sm = run['episodes'], run['updates'], run['summary']
    last = ep['env_steps'] > ep['env_steps'].max() - LAST  # amended criterion: episodes ending in (E - 500k, E]
    f = {'S (last 500k)': float(ep['stages_cleared'][last].mean()),
         'clear share (last 500k, mean of 5 windows)': float(per_window(ep, ep['stages_cleared'] >= 1)[-5:].mean()),
         'guard events': int((ep['end'] == '2-1_guard').sum()), 'stopped non-finite at': sm.get('stopped_nonfinite_at')}
    assert f['guard events'] == sm['guard_events'], 'episodes.csv and summary.json disagree on guard events'
    if u is not None:
        u_last = u['env_steps'] > u['env_steps'].max() - LAST
        f |= {'max abs Q raw (whole run)': float(np.nanmax(u['q_abs_max_raw'])),
              'TD loss raw (last 500k)': float(u['td_loss'][u_last].mean()) / sm['config']['reward_scale'] ** 2,
              'median pre-clip grad norm': float(np.median(u['grad_norm']))}
    return f


def verdict(on: list[float], off: list[float]) -> dict:
    """22e0d06: LN-on > LN-off iff (a) higher in all 3 seed pairs AND (b) mean diff > larger max-min spread."""
    a = all(x > y for x, y in zip(on, off))
    diff, spread = float(np.mean(on) - np.mean(off)), float(max(np.ptp(on), np.ptp(off)))
    return {'(a) all 3 pairs': a, 'mean difference': diff, 'larger spread': spread, '(b) difference > spread': diff > spread,
            'verdict': 'LN-on > LN-off' if a and diff > spread else 'LN-on not shown better than LN-off'}


def main() -> None:
    done = {(g, s): r for g, rel in RUNS.items() for s in SEEDS if (r := load(REPO_ROOT / 'runs' / rel / str(s)))}
    print('not finished:', [f'{rel}/{s}' for g, rel in RUNS.items() for s in SEEDS if (g, s) not in done] or 'none')
    fs = {k: facts(r) for k, r in done.items()}
    out = {'ablation': verdict(*[[fs[(g, s)]['S (last 500k)'] for s in SEEDS] for g in (ON, OFF)])}
    cell = lambda v: f'{v:.4g}' if isinstance(v, float) else str(v)
    keys = list(dict.fromkeys(k for f in fs.values() for k in f))
    rows = [{'run': g, **{k: ' / '.join(cell(fs[(g, s)].get(k, '')) for s in SEEDS) for k in keys}}
            for g in RUNS if all((g, s) in fs for s in SEEDS)]
    text = '\n'.join(['# cand5m ablation (scripts/analyse_cand5m.py)', '', f'Seeds 0 / 1 / 2. |Q| bound with stage '
                      f'bonuses: {BOUND_STAGES} raw.', '', markdown_table(rows), '', '```', json.dumps(out, indent=1), '```'])
    (OUT / 'cand5m.md').write_text(text + '\n')
    (OUT / 'cand5m.json').write_text(json.dumps(out | {'facts': {f'{RUNS[g]}/{s}': f for (g, s), f in fs.items()}}, indent=1))
    print(text)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for (g, s), r in done.items():
        ax.plot((np.arange(TOTAL // WINDOW) + 0.5) * WINDOW, per_window(r['episodes'], r['episodes']['stages_cleared']),
                color=COLORS[g], lw=2, ls=('-', '--', ':')[s], label=f'{g}, seed {s}')
    ax.axvspan(TOTAL - LAST, TOTAL, color='#dddddd', zorder=0, label='last 500k (criterion)')
    ax.set(xlabel='env steps', ylabel='mean stages cleared per episode (100k windows)', ylim=(0, None))
    ax.grid(alpha=0.3), ax.legend(fontsize=8), fig.tight_layout(), fig.savefig(OUT / 'cand5m_ablation_S.png', dpi=120)


if __name__ == '__main__':
    main()

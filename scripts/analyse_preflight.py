"""Analysis of the step-07 PQN pre-flight (pqn_mario) and the step-07b clipping stress test (pqn_stress).

Why: step 07b applies three rules pre-registered in PROJECT_LOG:
- the pre-flight criterion (commit 6b594f5);
- the 03b LayerNorm criterion;
- the stress-test criterion (faaf0c0).
It uses the 03b/06b tools on the same axes as the DDQN seeds and the 06a variants v1 and v3.
The stress part runs only once all four stress tasks have a summary.json.

Run (CPU node): source scripts/env.sh && python scripts/analyse_preflight.py
"""
import json

import numpy as np

from scripts.analyse_overnight import markdown_table
from scripts.analyse_pqn_smoke import BOUND, LAST, OUT, load_runs, plot_episodes, plot_updates, summary_rows
from src.runinfo import REPO_ROOT

PREFLIGHT_FIRST_CLEAR = 400_000  # LN-on must first clear 1-1 before this, in both seeds
PREFLIGHT_SHARE = 0.5            # ... and clear it in >= this share of its last-100k episodes


def stress_complete() -> bool:
    return len(list((REPO_ROOT / 'runs' / 'pqn_stress').glob('ln_*/[0-9]/summary.json'))) == 4


def seeds(runs: dict, name: str) -> list[dict]:
    return [r for r in runs.values() if r['name'] == name]


def last_window(r: dict, key: str, table: str = 'updates') -> np.ndarray:
    """Values of `key` logged in the last LAST env steps the run reached."""
    t = r[table]
    return t[key][t['env_steps'] > t['env_steps'].max() - LAST]


def run_facts(r: dict) -> dict:
    """Per-run numbers the criteria need, on the whole run and on its last 100k env steps."""
    u, ep = r['updates'], r['episodes']
    cleared = ep['env_steps'][ep['stages_cleared'] >= 1]
    summary = json.load(open(r['dir'] / 'summary.json'))
    first100 = u['env_steps'] <= LAST
    return {'max |Q| raw (whole run)': round(float(np.nanmax(u['q_abs_max_raw'])), 1),
            'max |Q| raw (last 100k)': round(float(np.nanmax(last_window(r, 'q_abs_max_raw'))), 1),
            'TD loss raw (first 100k)': round(float(np.nanmean(u['td_loss_raw'][first100])), 2),
            'TD loss raw (last 100k)': round(float(np.nanmean(last_window(r, 'td_loss_raw'))), 2),
            'grad norm (median, whole run)': round(float(np.nanmedian(u['grad_norm'])), 2),
            'grad norm (max)': round(float(np.nanmax(u['grad_norm'])), 1),
            'first 1-1 clear': int(cleared.min()) if len(cleared) else None,
            'clear share (last 100k)': round(float((last_window(r, 'stages_cleared', 'episodes') >= 1).mean()), 3),
            'mean max_x (last 100k)': round(float(last_window(r, 'max_x', 'episodes').mean()), 1),
            'stopped non-finite at': summary.get('stopped_nonfinite_at')}


def ln_criterion_03b(facts: dict, on: str, off: str) -> dict:
    """03b: visible if (i) LN-off max|Q| raw > 1,200, or (ii) the max_x gap between conditions (seed means,
    last 100k) exceeds the gap between the two seeds of each condition. TD-loss growth is judged by eye."""
    mx = {c: [f['mean max_x (last 100k)'] for k, f in facts.items() if k.startswith(c + '/')] for c in (on, off)}
    gap = abs(np.mean(mx[on]) - np.mean(mx[off]))
    seed_gaps = {c: abs(v[0] - v[1]) for c, v in mx.items()}
    above = any(f['max |Q| raw (whole run)'] > BOUND for k, f in facts.items() if k.startswith(off + '/'))
    return {'(i) LN-off above 1,200': above, 'condition gap': round(gap, 1), 'seed gaps': seed_gaps,
            '(ii) gap > both seed gaps': bool(gap > max(seed_gaps.values())),
            'visible': bool(above or gap > max(seed_gaps.values()))}


def preflight_verdict(facts: dict) -> dict:
    on = [f for k, f in facts.items() if k.startswith('mario_ln_on/')]
    early = all(f['first 1-1 clear'] is not None and f['first 1-1 clear'] < PREFLIGHT_FIRST_CLEAR for f in on)
    share = all(f['clear share (last 100k)'] >= PREFLIGHT_SHARE for f in on)
    return {'first clear < 400k, both seeds': early, 'share >= 0.5, both seeds': share, 'passes': early and share}


def stress_verdict(facts: dict) -> dict:
    """faaf0c0: LN-off > 1,200 or non-finite in >= 1 seed, while LN-on stays below 1,200 in both seeds."""
    off = [f for k, f in facts.items() if k.startswith('stress_ln_off/')]
    on = [f for k, f in facts.items() if k.startswith('stress_ln_on/')]
    off_unstable = any(f['max |Q| raw (whole run)'] > BOUND or f['stopped non-finite at'] for f in off)
    on_stable = all(f['max |Q| raw (whole run)'] <= BOUND and not f['stopped non-finite at'] for f in on)
    effect = off_unstable and on_stable
    return {'LN-off unstable (>= 1 seed)': off_unstable, 'LN-on stable (both seeds)': on_stable,
            'verdict': 'instability without LN' if effect else 'no instability without LN or clipping'}


def two_by_two(facts: dict) -> list[dict]:
    """Rows LN x clipping; each cell lists seed 0 / seed 1."""
    rows = []
    for exp, clip in (('mario', 'on (10)'), ('stress', 'off')):
        for ln in ('on', 'off'):
            fs = [facts[f'{exp}_ln_{ln}/{s}'] for s in (0, 1) if f'{exp}_ln_{ln}/{s}' in facts]
            cell = lambda key: ' / '.join(str(f[key]) for f in fs)
            rows.append({'LayerNorm': ln, 'clipping': clip, **{k: cell(k) for k in (
                'max |Q| raw (whole run)', 'TD loss raw (last 100k)', 'first 1-1 clear', 'clear share (last 100k)',
                'grad norm (median, whole run)', 'stopped non-finite at')}})
    return rows


def main() -> None:
    stress = stress_complete()
    exps = ('pqn_diag', 'pqn_mario') + (('pqn_stress',) if stress else ())
    runs = load_runs(exps, ddqn_seeds=(0, 1), prefixed=('pqn_mario', 'pqn_stress'))
    preflight = {k: r for k, r in runs.items() if r['name'] in ('v1_reuse', 'v3_eps', 'mario_ln_on', 'mario_ln_off',
                                                                'ddqn_ref')}
    plot_updates(preflight, tag='_preflight')
    plot_episodes(preflight, tag='_preflight')
    pqn = {k: r for k, r in runs.items() if r['name'].startswith(('mario', 'stress'))}
    facts = {k: run_facts(r) for k, r in pqn.items()}
    out = {'preflight': preflight_verdict(facts), 'ln_03b_clipping_on': ln_criterion_03b(facts, 'mario_ln_on', 'mario_ln_off')}
    sections = ['# PQN pre-flight and clipping stress test (step07b, generated by scripts/analyse_preflight.py)', '',
                '## Pre-flight runs vs v1, v3 and plain DDQN (03b columns)', '', markdown_table(summary_rows(preflight))]
    if stress:
        both = {k: r for k, r in runs.items() if r['name'].startswith(('mario', 'stress'))}
        plot_updates(both, tag='_stress')
        plot_episodes(both | {k: r for k, r in runs.items() if r['name'] == 'ddqn_ref'}, tag='_stress')
        out |= {'ln_03b_clipping_off': ln_criterion_03b(facts, 'stress_ln_on', 'stress_ln_off'),
                'stress': stress_verdict(facts)}
        sections += ['', '## 2 x 2: LayerNorm x gradient clipping (seed 0 / seed 1)', '', markdown_table(two_by_two(facts))]
    out['facts'] = facts
    sections += ['', '## Verdicts', '', '```', json.dumps({k: v for k, v in out.items() if k != 'facts'}, indent=1), '```']
    (OUT / 'preflight.json').write_text(json.dumps(out, indent=1, default=str))
    (OUT / 'preflight.md').write_text('\n'.join(sections) + '\n')
    print('\n'.join(sections))


if __name__ == '__main__':
    main()

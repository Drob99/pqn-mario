"""Pre-registered comparisons -> results/analysis/criteria.csv (one row per comparison).

Why: every verdict in the report must come from one script that applies docs/preregistration.md as written,
to the official export on main (results/data/ logs, runs/ summaries). Nothing here chooses a rule: the rows
below are the pre-registered comparisons, no others. S is the step-08a function (scripts/analyse_cand5m.py
facts), imported, not rewritten; so is the 1-1 clear share of the original ablation rule. A condition without exported data gives "data pending"; a run that did not
reach the 5M budget gets no verdict (§i).

Run (CPU): source scripts/env.sh && python scripts/analyze_conditions.py [--out PATH]
"""
import argparse
import csv
import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.analyse_cand5m import SEEDS, TOTAL, facts
from scripts.make_figures import PATHS  # condition id -> path, the same map the figures use (tested)
from src.runinfo import REPO_ROOT

FIELDS = ['comparison', 'arm', 'reference', 'n_seeds', 'S_arm_mean', 'S_arm_min', 'S_arm_max', 'S_ref_mean',
          'S_ref_min', 'S_ref_max', 'mean_diff', 'pairs_ordered', 'criterion_a', 'criterion_b', 'gap_fraction_f',
          'verdict', 'prereg_section', 'metric']
# metric name in criteria.csv -> key of analyse_cand5m.facts(). The S_* columns hold the row's metric.
METRICS = {'S': 'S (last 500k)', 'clear_share_1-1': 'clear share (last 500k, mean of 5 windows)'}


@dataclass
class AnalysisConfig:
    data_dir: Path = REPO_ROOT / 'results' / 'data'   # episodes.csv.gz per condition and seed
    runs_dir: Path = REPO_ROOT / 'runs'               # summary.json per condition and seed (completion check)
    out: Path = REPO_ROOT / 'results' / 'analysis' / 'criteria.csv'
    f_most: float = 0.75   # §c: f >= 0.75 -> "delivers most of the gain" (inclusive)
    f_none: float = 0.25   # §c: f <= 0.25 -> "does not deliver the gain" (inclusive)


# (comparison, arm, reference, kind, prereg_section, metric, verdict words). Kinds:
#   one_sided: 08a rule, arm > reference only -> (holds, does not hold)
#   two_sided: 08a rule in both directions (§f, §g) -> (arm wins, reference wins, neither)
#   gap:       §c gap fraction; reference is pqn_noln, the denominator also uses pqn
#   descriptive: numbers only, no verdict (§k)
# The LN ablation has two rows (Omar, step 12a): bd48de8 was committed before every 5M run started (primary);
# f3a7998 amended the metric to S 4 min after the first run started, before any result.
LN_WORDS = ('LN-on > LN-off', 'LN-on not shown better than LN-off')
COMPARISONS = [
    ('ablation_ln', 'pqn', 'pqn_noln', 'one_sided', 'PROJECT_LOG 07c (bd48de8)', 'clear_share_1-1', LN_WORDS),
    ('ablation_ln_S', 'pqn', 'pqn_noln', 'one_sided', 'PROJECT_LOG 07c-amend (f3a7998): amendment 4 min after '
     'the first 5M run started, before any result', 'S', LN_WORDS),
    ('var1_lambda', 'pqn', 'pqn_lambda0', 'one_sided', '§b', 'S', ('λ 0.65 > λ 0', 'λ 0.65 not shown better than λ 0')),
    ('var2_gap_ln_dense', 'pqn_ln_dense', 'pqn_noln', 'gap', '§c', 'S', None),
    ('var2_gap_ln_conv', 'pqn_ln_conv', 'pqn_noln', 'gap', '§c', 'S', None),
    ('var2_08a_ln_dense', 'pqn_ln_dense', 'pqn_noln', 'one_sided', '§c (also reported)', 'S',
     ('pqn_ln_dense > pqn_noln', 'pqn_ln_dense not shown better than pqn_noln')),
    *[(f'expB_lambda{tag}', f'pqn_lambda{tag}', 'pqn', 'two_sided', '§f', 'S',
       (f'λ={x} beats 0.65', f'0.65 beats λ={x}', 'no difference by our criterion'))
      for tag, x in (('0', '0'), ('035', '0.35'), ('050', '0.5'), ('090', '0.9'), ('100', '1'))],
    *[(f'expC_epochs{e}', f'pqn_epochs{e}', 'pqn', 'two_sided', '§g', 'S',
       (f'E={e} beats E=8', f'E=8 beats E={e}', 'no difference by our criterion')) for e in (2, 4)],
    ('suppl_ddqn_g099', 'ddqn_g099', 'pqn', 'descriptive', '§k', 'S', None),
]


def read_episodes_gz(path: Path) -> dict[str, np.ndarray]:
    """One episodes.csv.gz -> {column: (episodes,) array}. Same types as scripts/analyse_pqn_smoke.read_csv,
    which cannot be reused here because it opens plain .csv files only."""
    with gzip.open(path, 'rt', encoding='utf-8', newline='') as f:  # explicit: Windows defaults to cp1252
        rows = list(csv.DictReader(f))
    return {k: np.array([r[k] for r in rows], dtype=float if k not in ('furthest_stage', 'end') else object)
            for k in rows[0]}


def condition_metrics(cond: str, cfg: AnalysisConfig) -> tuple[dict[str, list[float]] | None, str]:
    """{metric: value per seed (seeds 0, 1, 2)} and '' if complete; otherwise (None, why there is no verdict)."""
    runs = []
    for s in SEEDS:
        ep_path = cfg.data_dir / PATHS[cond] / str(s) / 'episodes.csv.gz'
        sm_path = cfg.runs_dir / PATHS[cond] / str(s) / 'summary.json'
        if not ep_path.exists() or not sm_path.exists():
            return None, 'data pending'
        summary = json.loads(sm_path.read_text(encoding='utf-8'))
        if summary['total_env_steps'] < TOTAL:  # §i: an unfinished run gets no verdict; §k: no S from it
            return None, f'no verdict: {cond} seed {s} unfinished at {summary["total_env_steps"]} env steps (§i)'
        runs.append(facts({'episodes': read_episodes_gz(ep_path), 'updates': None, 'summary': summary}))
    return {m: [f[key] for f in runs] for m, key in METRICS.items()}, ''


def criterion_08a(arm: list[float], ref: list[float], direction: int) -> tuple[int, bool, bool]:
    """08a rule in one direction (+1: arm above reference, -1: reference above arm), seeds paired s with s.
    Returns (pairs ordered that way, (a) all 3 pairs, (b) mean difference beyond the larger max-min spread)."""
    pairs = sum(direction * (x - y) > 0 for x, y in zip(arm, ref))
    diff = float(np.mean(arm) - np.mean(ref))
    spread = float(max(np.ptp(arm), np.ptp(ref)))
    return pairs, pairs == len(SEEDS), direction * diff > spread


def gap_verdict(f: float, cfg: AnalysisConfig) -> str:
    """§c table: f >= 0.75, 0.25 < f < 0.75, f <= 0.25."""
    if f >= cfg.f_most:
        return 'LN on this part delivers most of the gain'
    return 'does not deliver the gain' if f <= cfg.f_none else 'partial'


def num(x: float) -> str:
    return f'{x:.6f}'


def compare(row: dict, kind: str, words, A: list[float], R: list[float], pqn: list[float],
            cfg: AnalysisConfig) -> None:
    """Fill the criterion fields and the verdict of one complete comparison (all values present).
    A, R, pqn: the row's metric per seed for the arm, the reference and pqn (pqn is used by the gap only)."""
    row['mean_diff'] = num(float(np.mean(A) - np.mean(R)))
    if kind == 'descriptive':
        row['verdict'] = 'descriptive, no verdict'
    elif kind == 'gap':  # §c: f = (S̄_arm − S̄_pqn_noln) / (S̄_pqn − S̄_pqn_noln)
        denominator = float(np.mean(pqn) - np.mean(R))
        if denominator == 0:
            row['verdict'] = 'f undefined: mean S of pqn equals mean S of pqn_noln'
        else:
            f = float(np.mean(A) - np.mean(R)) / denominator
            row['gap_fraction_f'], row['verdict'] = num(f), gap_verdict(f, cfg)
    else:  # 08a rule; two-sided: only the direction of the mean difference can hold, so test that one
        direction = 1 if kind == 'one_sided' or np.mean(A) > np.mean(R) else -1
        pairs, a, b = criterion_08a(A, R, direction)
        row |= {'pairs_ordered': pairs, 'criterion_a': a, 'criterion_b': b}
        if kind == 'one_sided':
            row['verdict'] = words[0] if a and b else words[1]
        else:
            row['verdict'] = words[2] if not (a and b) else words[0] if direction == 1 else words[1]


def analyze(cfg: AnalysisConfig) -> tuple[list[dict], dict]:
    """All comparisons -> (rows with FIELDS, {condition: S per seed or None})."""
    conds = {c for _, arm, ref, *_ in COMPARISONS for c in (arm, ref)} | {'pqn'}
    loaded = {c: condition_metrics(c, cfg) for c in sorted(conds)}
    M = {c: v for c, (v, _) in loaded.items()}
    rows = []
    for name, arm, ref, kind, section, metric, words in COMPARISONS:
        row = dict.fromkeys(FIELDS, '') | {'comparison': name, 'arm': arm, 'reference': ref,
                                           'prereg_section': section, 'metric': metric}
        for side, c in (('arm', arm), ('ref', ref)):
            if M[c] is not None:
                v = M[c][metric]
                row |= {f'S_{side}_mean': num(np.mean(v)), f'S_{side}_min': num(min(v)), f'S_{side}_max': num(max(v))}
        needed = [arm, ref] + (['pqn'] if kind == 'gap' else [])
        missing = [loaded[c][1] for c in needed if M[c] is None]
        if missing:  # an unfinished run outranks plain missing data in the message
            row['verdict'] = next((m for m in missing if m != 'data pending'), 'data pending')
        else:
            row['n_seeds'] = len(SEEDS)
            compare(row, kind, words, M[arm][metric], M[ref][metric], M['pqn'][metric], cfg)
        rows.append(row)
    return rows, {c: (v['S'] if v else None) for c, v in M.items()}


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:  # verdicts contain 'λ' and '§' (Ans, N7)
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=AnalysisConfig.out)
    p.add_argument('--data-dir', type=Path, default=AnalysisConfig.data_dir)
    p.add_argument('--runs-dir', type=Path, default=AnalysisConfig.runs_dir)
    args = p.parse_args()
    cfg = AnalysisConfig(data_dir=args.data_dir, runs_dir=args.runs_dir, out=args.out)
    rows, S = analyze(cfg)
    write_csv(rows, cfg.out)
    for c, v in S.items():
        print(f'S {c:15s}', ' / '.join(f'{x:.4f}' for x in v) if v else '-')
    for r in rows:
        print(f"{r['comparison']:18s} {r['S_arm_mean'] or '-':>9s} {r['S_ref_mean'] or '-':>9s} "
              f"{r['mean_diff'] or '-':>10s} {str(r['pairs_ordered']):>2s} {str(r['criterion_a']):>5s} "
              f"{str(r['criterion_b']):>5s} {r['gap_fraction_f'] or '-':>9s}  {r['verdict']}")
    print('wrote', cfg.out)


if __name__ == '__main__':
    main()

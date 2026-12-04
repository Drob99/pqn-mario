"""Checks of scripts/analyze_conditions.py on tiny synthetic exports with hand-computed answers.

Why: criteria.csv decides every pre-registered verdict, so each rule must be shown to give the answer the
preregistration says, including at its edges: (a) without (b), f exactly at 0.75 and 0.25 (inclusive), f
undefined, a missing condition, an unfinished run, and the two LN-ablation rows (clear share and S). Each
synthetic run has one episode in each of the last five 100k windows, all with stages_cleared = the wanted S
(so the 1-1 clear share is 1 if S >= 1, else 0), and one early episode (9 stages) that must not count.
Run: source scripts/env.sh && python tests/test_analyze_conditions.py
"""
import csv
import gzip
import json
import tempfile
import warnings
from pathlib import Path

from scripts import analyze_conditions as ac
from scripts.make_figures import PATHS

BUDGET = 5_000_192  # PQN runs end at a whole rollout past 5M


def run(spec: dict, unfinished: frozenset = frozenset()) -> dict:
    """spec: condition -> S for seeds 0, 1, 2. Writes the export, runs the analysis -> {comparison: row}."""
    with tempfile.TemporaryDirectory() as tmp:
        cfg = ac.AnalysisConfig(data_dir=Path(tmp) / 'data', runs_dir=Path(tmp) / 'runs', out=Path(tmp) / 'c.csv')
        for cond, values in spec.items():
            total = 4_000_000 if cond in unfinished else BUDGET
            for s, v in enumerate(values):
                ep = cfg.data_dir / PATHS[cond] / str(s)
                ep.mkdir(parents=True)
                ends = [total - 450_000, total - 350_000, total - 250_000, total - 150_000, total]  # 5 windows
                with gzip.open(ep / 'episodes.csv.gz', 'wt', encoding='utf-8') as f:
                    f.write('env_steps,stages_cleared,end\n1000,9,stall_kill\n')
                    f.writelines(f'{e},{v},flag\n' for e in ends)
                sm = cfg.runs_dir / PATHS[cond] / str(s)
                sm.mkdir(parents=True)
                (sm / 'summary.json').write_text(json.dumps({'total_env_steps': total, 'guard_events': 0}))
        with warnings.catch_warnings():  # facts() averages 100k windows; most are empty in 2-episode logs
            warnings.simplefilter('ignore', RuntimeWarning)
            rows, _ = ac.analyze(cfg)
        ac.write_csv(rows, cfg.out)
        with cfg.out.open(encoding='utf-8') as f:
            assert next(csv.reader(f)) == ac.FIELDS
    return {r['comparison']: r for r in rows}


def test_a_without_b() -> None:
    # spread = max(1.2 - 1.0, 1.1 - 0.9) = 0.2 > mean difference 1.1 - 1.0 = 0.1; every pair still ordered
    r = run({'pqn': [1.0, 1.1, 1.2], 'pqn_noln': [0.9, 1.0, 1.1]})['ablation_ln_S']
    assert (r['pairs_ordered'], r['criterion_a'], r['criterion_b']) == (3, True, False), r
    assert r['mean_diff'] == '0.100000' and r['S_arm_mean'] == '1.100000', r
    assert r['verdict'] == 'LN-on not shown better than LN-off', r
    print('passed test_a_without_b')


def test_two_ablation_rows() -> None:
    # S 2 vs 1: S row holds. Clear share 1 vs 1 (both S >= 1): no pair ordered, so the clear-share row does not.
    rows = run({'pqn': [2.0] * 3, 'pqn_noln': [1.0] * 3})
    cs, s = rows['ablation_ln'], rows['ablation_ln_S']
    assert (cs['metric'], cs['prereg_section']) == ('clear_share_1-1', 'PROJECT_LOG 07c (bd48de8)'), cs
    assert (cs['S_arm_mean'], cs['S_ref_mean'], cs['pairs_ordered']) == ('1.000000', '1.000000', 0), cs
    assert cs['verdict'] == 'LN-on not shown better than LN-off', cs
    assert s['metric'] == 'S' and s['prereg_section'].startswith('PROJECT_LOG 07c-amend (f3a7998)'), s
    assert (s['S_arm_mean'], s['mean_diff'], s['verdict']) == ('2.000000', '1.000000', 'LN-on > LN-off'), s
    assert all(r['metric'] == 'S' for name, r in rows.items() if name != 'ablation_ln')
    print('passed test_two_ablation_rows')


def test_gap_fraction_boundaries() -> None:
    # pqn 1, pqn_noln 0, so f = S_arm exactly: 0.75 and 0.25 are on the inclusive edges, 0.5 is between
    rows = run({'pqn': [1.0] * 3, 'pqn_noln': [0.0] * 3, 'pqn_ln_dense': [0.75] * 3, 'pqn_ln_conv': [0.25] * 3})
    assert rows['var2_gap_ln_dense']['gap_fraction_f'] == '0.750000'
    assert rows['var2_gap_ln_dense']['verdict'] == 'LN on this part delivers most of the gain'
    assert rows['var2_gap_ln_conv']['gap_fraction_f'] == '0.250000'
    assert rows['var2_gap_ln_conv']['verdict'] == 'does not deliver the gain'
    assert rows['var2_08a_ln_dense']['verdict'] == 'pqn_ln_dense > pqn_noln'  # 0.75 vs 0, spread 0
    rows = run({'pqn': [1.0] * 3, 'pqn_noln': [0.0] * 3, 'pqn_ln_dense': [0.5] * 3})
    assert rows['var2_gap_ln_dense']['verdict'] == 'partial', rows['var2_gap_ln_dense']
    assert rows['var2_gap_ln_conv']['verdict'] == 'data pending'
    print('passed test_gap_fraction_boundaries')


def test_gap_fraction_undefined() -> None:
    r = run({'pqn': [0.5] * 3, 'pqn_noln': [0.5] * 3, 'pqn_ln_dense': [0.7] * 3})['var2_gap_ln_dense']
    assert r['gap_fraction_f'] == '' and r['verdict'].startswith('f undefined'), r
    print('passed test_gap_fraction_undefined')


def test_missing_and_unfinished() -> None:
    rows = run({'pqn': [1.0] * 3, 'pqn_noln': [0.0] * 3, 'pqn_lambda100': [0.5] * 3},
               unfinished=frozenset({'pqn_lambda100'}))
    assert rows['suppl_ddqn_g099']['verdict'] == 'data pending', rows['suppl_ddqn_g099']
    assert rows['suppl_ddqn_g099']['S_ref_mean'] == '1.000000' and rows['suppl_ddqn_g099']['S_arm_mean'] == ''
    assert rows['expB_lambda100']['verdict'] == \
        'no verdict: pqn_lambda100 seed 0 unfinished at 4000000 env steps (§i)', rows['expB_lambda100']
    print('passed test_missing_and_unfinished')


def test_two_sided() -> None:
    rows = run({'pqn': [1.2, 1.3, 1.25], 'pqn_lambda100': [0.5, 0.6, 0.4], 'pqn_epochs2': [1.5, 1.6, 1.55],
                'pqn_epochs4': [1.3, 1.2, 1.25], 'ddqn_g099': [0.8, 0.9, 0.7]})
    assert rows['expB_lambda100']['verdict'] == '0.65 beats λ=1', rows['expB_lambda100']   # -0.75 vs spread 0.2
    assert rows['expC_epochs2']['verdict'] == 'E=2 beats E=8', rows['expC_epochs2']        # +0.3 vs spread 0.1
    assert rows['expC_epochs4']['verdict'] == 'no difference by our criterion'           # same mean
    assert rows['suppl_ddqn_g099']['verdict'] == 'descriptive, no verdict'
    assert rows['suppl_ddqn_g099']['mean_diff'] == '-0.450000'
    print('passed test_two_sided')


if __name__ == '__main__':
    for test in (test_a_without_b, test_two_ablation_rows, test_gap_fraction_boundaries, test_gap_fraction_undefined,
                 test_missing_and_unfinished, test_two_sided):
        test()
    print('ANALYZE_CONDITIONS_TESTS_OK')

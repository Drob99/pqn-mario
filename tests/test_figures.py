"""Checks of the figure pipeline (ans-02): the style table and a full run on a tiny synthetic CSV.

Why: the figures are the only way readers see our results, so (1) every condition must have one fixed,
distinct style, and (2) the script must turn known logs into known numbers, and stop on a mismatch.
Run: PYTHONPATH="starter:." python tests/test_figures.py   (Windows: "starter;.")
"""
import contextlib
import csv
import gzip
import io
import re
import tempfile
from fnmatch import fnmatch
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts import make_figures as mf
from scripts.palette import LINESTYLE, PALETTE, STYLE

MPL_LINESTYLE = {'solid': '-', 'dashed': '--', 'dotted': ':', 'dash-dot': '-.'}


def test_palette_matches_report() -> None:
    """report/palette.md is the source of truth: same names and hexes, same line styles, and each condition
    drawn in the color and line style of its role there (method, ablation, baseline, variation)."""
    text = (mf.REPO / 'report' / 'palette.md').read_text(encoding='utf-8')
    colors = re.findall(r'^(\w+) (#[0-9A-Fa-f]{6}) (.*)$', text, flags=re.M)
    assert {name: hex_ for name, hex_, _ in colors} == PALETTE, 'scripts/palette.py differs from palette.md'
    styles = dict(re.findall(r'^(method|ablation|baseline|variations|supplementary) (\S+)$', text, flags=re.M))
    assert {role: MPL_LINESTYLE[s] for role, s in styles.items()} == LINESTYLE
    for name, hex_, use in colors:
        ids = re.search(r'\(([^)]*)\)', use)  # e.g. "variation 1, λ sweep (pqn_lambda*)"
        role = {'variation': 'variations'}.get(use.split()[0], use.split()[0])
        if role not in LINESTYLE:  # Ink, Slate, Sand: text and boxes, no condition
            continue
        conds = [c for c in STYLE if any(fnmatch(c, p.strip()) for p in ids.group(1).split(','))]
        assert conds, f'{name}: no condition matches {ids.group(1)}'
        for c in conds:
            assert STYLE[c][1:3] == (hex_, LINESTYLE[role]), (c, STYLE[c], name, role)
    print(f'  palette.md: {len(colors)} colors and {len(styles)} line styles match scripts/palette.py')


def test_style_table() -> None:
    """Every condition id in docs/conditions.md has a style; colors come from the palette; no two conditions
    share color + line style + marker."""
    table = (mf.REPO / 'docs' / 'conditions.md').read_text(encoding='utf-8')
    ids = {line.split('`')[1] for line in table.splitlines() if line.startswith('| `')}
    assert ids == set(STYLE) == set(mf.PATHS), (ids ^ set(STYLE), ids ^ set(mf.PATHS))
    assert all(color in PALETTE.values() for _, color, _, _ in STYLE.values())
    looks = [(color, ls, marker) for _, color, ls, marker in STYLE.values()]
    assert len(set(looks)) == len(looks), 'two conditions would look the same'
    print(f'  {len(ids)} condition ids, each with its own palette color/line/marker')


def write_run(run_dir: Path, stages: float, rng: np.random.Generator) -> None:
    """A tiny run: 200 episodes spread over 5M env steps, every one clearing `stages` stages, and one
    update row per 50k steps. Only the columns make_figures reads carry meaning."""
    run_dir.mkdir(parents=True)
    steps = np.sort(rng.integers(1, mf.CFG.total + 1, 200))
    with gzip.open(run_dir / 'episodes.csv.gz', 'wt') as f:
        f.write('env_steps,env,return,length,lives_lost,max_x,furthest_stage,stages_cleared,end\n')
        f.writelines(f'{s},0,0,0,0,0,1,{stages},game_over\n' for s in steps)
    u_steps = np.arange(50_000, mf.CFG.total + 1, 50_000)
    with gzip.open(run_dir / 'updates.csv.gz', 'wt') as f:
        f.write('env_steps,grad_norm,steps_per_s\n')
        f.writelines(f'{s},{1 + stages},1000\n' for s in u_steps)


def test_fig1a_ddqn_g099() -> None:
    """Fig. 1a draws ddqn_g099 next to ddqn when its CSVs exist (WarmGrey, dashed, 'x'), and skips it cleanly,
    with a "data pending" warning, before Thursday's export."""
    assert mf.FIG1A == ('pqn', 'ddqn', 'ddqn_g099')
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as tmp:
        data_dir = Path(tmp) / 'data'
        for cond in ('pqn', 'ddqn'):
            for seed in mf.CFG.seeds:
                write_run(data_dir / mf.PATHS[cond] / str(seed), 1.0, rng)
        for present in (False, True):
            if present:
                for seed in mf.CFG.seeds:
                    write_run(data_dir / mf.PATHS['ddqn_g099'] / str(seed), 0.5, rng)
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                data = {c: mf.load_condition(c, data_dir) for c in mf.FIG1A}
            fig, ax = plt.subplots()
            mf.curves_S(ax, data, mf.FIG1A)
            lines = {l.get_label(): l for l in ax.lines}
            plt.close(fig)
            label = mf.STYLE['ddqn_g099'][0]
            if not present:
                assert 'ddqn_g099 skipped (data pending)' in log.getvalue(), log.getvalue()
                assert set(lines) == {mf.STYLE['pqn'][0], mf.STYLE['ddqn'][0]}
            else:
                g = lines[label]
                assert (g.get_color(), g.get_linestyle(), g.get_marker()) == (PALETTE['WarmGrey'], '--', 'x')
                assert len(lines) == 3
        print('  Fig. 1a: ddqn_g099 skipped with "data pending" when missing; drawn WarmGrey/--/x when present')


HELDOUT_FIELDS = ['condition', 'seed', 'checkpoint', 'checkpoint_env_steps', 'n_episodes', 'max_x_mean',
                  'max_x_min', 'max_x_max', 'completion_rate', 'role']


def write_heldout(path: Path, values: dict, random: float = 300.0) -> None:
    """values: {cond: {seed: {env_steps: max_x_mean}}} -> a summary.csv like results/heldout/summary.csv."""
    rows = [{'condition': c, 'seed': s, 'checkpoint': f'{c}/{s}/{k}.pt', 'checkpoint_env_steps': k,
             'n_episodes': 10, 'max_x_mean': v, 'max_x_min': v, 'max_x_max': v, 'completion_rate': 0, 'role': 'main'}
            for c, seeds in values.items() for s, steps in seeds.items() for k, v in steps.items()]
    rows.append({'condition': 'random', 'seed': '', 'checkpoint': '', 'checkpoint_env_steps': '', 'n_episodes': 10,
                 'max_x_mean': random, 'max_x_min': random, 'max_x_max': random, 'completion_rate': 0, 'role': 'main'})
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=HELDOUT_FIELDS)
        w.writeheader()
        w.writerows(rows)


# pqn and ddqn: two checkpoints per seed (a curve); ddqn_g099: final only (a point at 5M).
HELDOUT_VALUES = {'pqn': {0: {1000: 100, 2000: 400}, 1: {1000: 200, 2000: 500}, 2: {1000: 300, 2000: 900}},
                  'ddqn': {s: {1000: 50, 2000: 60} for s in (0, 1, 2)},
                  'ddqn_g099': {0: {5_000_000: 40}, 1: {5_000_000: 41}, 2: {5_000_000: 42}}}


def test_fig1b_heldout() -> None:
    """Fig. 1b: seed mean (of each seed's episode mean) with the min-max band at matching checkpoints; a
    final-only condition as a point at its step with a min-max bar; the random policy as a horizontal line;
    paper names only; seeds evaluated at different steps are rejected."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'summary.csv'
        write_heldout(path, HELDOUT_VALUES, random=300.0)
        curves, random = mf.heldout_curves(path)
        assert random == 300.0 and list(curves) == ['pqn', 'ddqn', 'ddqn_g099']
        mean, lo, hi = mf.band(curves['pqn'][1])
        assert list(curves['pqn'][0]) == [1000, 2000] and list(mean) == [200, 600] and list(hi) == [300, 900]
        fig, ax = plt.subplots()
        mf.heldout_panel(ax, path)
        lines = {l.get_label(): l for l in ax.lines}
        assert np.allclose(lines[mf.STYLE['pqn'][0]].get_ydata(), [200, 600])
        assert list(lines['random policy'].get_ydata()) == [300.0, 300.0]
        g = [c for c in ax.containers if c.get_label() == mf.STYLE['ddqn_g099'][0]][0]  # errorbar container
        assert np.allclose(g.lines[0].get_xydata(), [[5.0, 41.0]])
        assert (ax.get_xlabel(), ax.get_ylabel()) == ('Environment steps', 'Max x-position on 2-1')
        legend = ax.get_legend_handles_labels()[1]
        assert sorted(legend) == sorted([mf.STYLE[c][0] for c in mf.FIG1B] + ['random policy']), legend
        assert not [l for l in legend if re.search(r'pqn_|ddqn_|cand5m|var_', l)], legend
        plt.close(fig)
        bad = {**HELDOUT_VALUES, 'ddqn': {0: {1000: 50}, 1: {1000: 50}, 2: {1500: 50}}}
        write_heldout(path, bad)
        try:
            mf.heldout_curves(path)
        except AssertionError:
            pass
        else:
            raise AssertionError('seeds with different checkpoint steps were accepted')
    print('  Fig. 1b: seed mean + min-max band, final-only as a point, random line, paper names')


def test_runs_on_synthetic_csv() -> None:
    """pqn seeds clear 1, 1, 2 stages, pqn_noln 0, pqn_epochs2 0.5: final S must be exactly that, all three
    PDFs must be written, and a wrong reference must raise."""
    rng = np.random.default_rng(0)
    known = {'pqn': (1.0, 1.0, 2.0), 'pqn_noln': (0.0, 0.0, 0.0), 'pqn_epochs2': (0.5, 0.5, 0.5)}  # E=2: draws Fig. 3c
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for cond, values in known.items():
            for seed, stages in zip(mf.CFG.seeds, values):
                write_run(tmp / 'data' / mf.PATHS[cond] / str(seed), stages, rng)
        write_heldout(tmp / 'heldout.csv', HELDOUT_VALUES)
        mf.main(data_dir=tmp / 'data', fig_dir=tmp / 'pdf', preview_dir=tmp / 'png', reference=known,
                heldout=tmp / 'heldout.csv')
        for name in ('fig1_results', 'fig2_ablation', 'fig3_variations'):
            assert (tmp / 'pdf' / f'{name}.pdf').stat().st_size > 1000, name
            assert (tmp / 'png' / f'{name}.png').exists(), name
        data = {c: mf.load_condition(c, tmp / 'data') for c in known}
        assert [mf.final_S(r['episodes']) for r in data['pqn']] == [1.0, 1.0, 2.0]
        assert np.allclose(mf.window_hours(data['pqn'][0]['updates'])[-1], 4_950_000 / 1000 / 3600)
        try:
            mf.check_table(data, {'pqn': (1.0, 1.0, 1.5)})
        except ValueError as err:
            print('  wrong reference raises:', err)
        else:
            raise AssertionError('check_table accepted a wrong reference')



def test_pdfs_deterministic() -> None:
    """Two builds from the same synthetic logs give byte-identical PDFs (step 14: no creation date in the files)."""
    known = {'pqn': (1.0, 1.0, 2.0), 'pqn_noln': (0.0, 0.0, 0.0), 'pqn_epochs2': (0.5, 0.5, 0.5)}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        rng = np.random.default_rng(0)
        for cond, values in known.items():
            for seed, stages in zip(mf.CFG.seeds, values):
                write_run(tmp / 'data' / mf.PATHS[cond] / str(seed), stages, rng)
        write_heldout(tmp / 'heldout.csv', HELDOUT_VALUES)
        for build in ('a', 'b'):
            mf.main(data_dir=tmp / 'data', fig_dir=tmp / build, preview_dir=tmp / f'png_{build}', reference=known,
                    heldout=tmp / 'heldout.csv')
        for name in ('fig1_results', 'fig2_ablation', 'fig3_variations'):
            pdf_a, pdf_b = (tmp / 'a' / f'{name}.pdf').read_bytes(), (tmp / 'b' / f'{name}.pdf').read_bytes()
            assert pdf_a == pdf_b, f'{name}.pdf differs between two builds'
            assert b'/CreationDate' not in pdf_a, name


if __name__ == '__main__':
    for test in (test_palette_matches_report, test_style_table, test_fig1a_ddqn_g099, test_fig1b_heldout,
                 test_runs_on_synthetic_csv, test_pdfs_deterministic):
        test()
        print('passed', test.__name__)
    print('FIGURE_TESTS_OK')

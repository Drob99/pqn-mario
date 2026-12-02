"""Checks of the figure pipeline (ans-02): the style table and a full run on a tiny synthetic CSV.

Why: the figures are the only way readers see our results, so (1) every condition must have one fixed,
distinct style, and (2) the script must turn known logs into known numbers, and stop on a mismatch.
Run: PYTHONPATH="starter:." python tests/test_figures.py   (Windows: "starter;.")
"""
import contextlib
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
        mf.main(data_dir=tmp / 'data', fig_dir=tmp / 'pdf', preview_dir=tmp / 'png', reference=known)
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


if __name__ == '__main__':
    for test in (test_palette_matches_report, test_style_table, test_fig1a_ddqn_g099, test_runs_on_synthetic_csv):
        test()
        print('passed', test.__name__)
    print('FIGURE_TESTS_OK')

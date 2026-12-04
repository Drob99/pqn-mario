"""Regenerate every report figure (Fig. 1-3) from the exported training logs in results/data/.

Why: each curve in the report must be traceable to a CSV in git, and a late run should only mean running
this script again. A condition whose CSVs are not exported yet is skipped with a warning. The check table
compares every plotted run's final S with the reference values (step 08a), and any mismatch is an error.
Style: colors, line styles, markers and legend labels from report/palette.md (via scripts/palette.py); black
text, sans font at 8 pt (the figures are printed at their real width), no top/right spines, frameless legend
below the panels. Every curve differs from the others in its panel by line style and marker, not only color.
Run: PYTHONPATH="starter:." python scripts/make_figures.py
"""
import csv
import gzip
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # headless: no window, files only
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter

from scripts.palette import HATCH, PALETTE, RANDOM_STYLE, STYLE

REPO = Path(__file__).resolve().parents[1]
CM = 1 / 2.54  # inches per cm


@dataclass
class FigConfig:
    total: int = 5_000_000      # env-step budget of every condition
    last: int = 500_000         # final S: episodes ending in (E - 500k, E]  (preregistration, Definitions)
    window: int = 100_000       # one curve point per 100k env steps (step 08a per_window)
    seeds: tuple = (0, 1, 2)
    width_cm: float = 16.6      # A4 text width: 21 cm - 2 x 2.2 cm margins (report/main.tex)
    font_pt: float = 8.0
    tolerance: float = 5e-5     # step 08a reports S to 4 decimals


CFG = FigConfig()
# condition id -> path under results/data/ (docs/conditions.md, "runs/ path")
PATHS = {'pqn': 'cand5m_pqn/ln_on', 'pqn_noln': 'cand5m_pqn/ln_off', 'ddqn': 'cand5m_ddqn',
         'ddqn_g099': 'ddqn_g099',
         'pqn_lambda0': 'var_lambda/lam0', 'pqn_lambda035': 'var_lambda/lam035', 'pqn_lambda050': 'var_lambda/lam050',
         'pqn_lambda090': 'var_lambda/lam090', 'pqn_lambda100': 'var_lambda/lam100',
         'pqn_ln_conv': 'var_lnplace/ln_conv', 'pqn_ln_dense': 'var_lnplace/ln_dense',
         'pqn_epochs2': 'var_epochs/e2', 'pqn_epochs4': 'var_epochs/e4'}
# Fig. 1a: ddqn_g099 (gamma = 0.99) sits next to ddqn as the gamma confound check for §4 (Omar).
FIG1A = ('pqn', 'ddqn', 'ddqn_g099')
FIG1B = FIG1A  # Fig. 1b: the same three conditions on held-out 2-1 (results/heldout/summary.csv)
HELDOUT = REPO / 'results' / 'heldout' / 'summary.csv'
LAMBDA = {'pqn_lambda0': 0.0, 'pqn_lambda035': 0.35, 'pqn_lambda050': 0.5, 'pqn': 0.65,
          'pqn_lambda090': 0.9, 'pqn_lambda100': 1.0}
# Step 08a (PROJECT_LOG.md), final S for seeds 0 / 1 / 2. Replaced by results/analysis/criteria.csv in ans-04.
REFERENCE_S = {'pqn': (1.2404, 1.2826, 1.2706), 'pqn_noln': (0.8922, 0.8616, 0.8323)}


def read_csv_gz(path: Path, columns: tuple) -> dict:
    """Selected numeric columns of one .csv.gz -> {name: (rows,) float array}."""
    with gzip.open(path, 'rt') as f:
        table = np.genfromtxt(f, delimiter=',', names=True, usecols=columns)
    return {c: np.atleast_1d(table[c]) for c in columns}


def load_condition(cond: str, data_dir: Path) -> list | None:
    """All seeds of one condition -> [{'episodes': {...}, 'updates': {...} or None}] per seed, or None (with a
    warning) if any seed's episodes.csv.gz is missing. DDQN logs no updates.csv."""
    runs = []
    for s in CFG.seeds:
        run_dir = data_dir / PATHS[cond] / str(s)
        if not (run_dir / 'episodes.csv.gz').exists():
            print(f'WARNING: {cond} skipped (data pending), no {PATHS[cond]}/{s}/episodes.csv.gz')
            return None
        upd = run_dir / 'updates.csv.gz'
        runs.append({'episodes': read_csv_gz(run_dir / 'episodes.csv.gz', ('env_steps', 'stages_cleared')),
                     'updates': read_csv_gz(upd, ('env_steps', 'grad_norm', 'steps_per_s')) if upd.exists() else None})
    return runs


def final_S(ep: dict) -> float:
    """Step 08a S: mean stages_cleared over episodes whose end step is in (E - 500k, E], E = last logged step."""
    in_last = ep['env_steps'] > ep['env_steps'].max() - CFG.last
    return float(ep['stages_cleared'][in_last].mean())


def window_index(env_steps: np.ndarray) -> np.ndarray:
    """Window k = env_steps // 100k; steps just past 5M (E = 5,000,192) go to the last window (step 08a)."""
    n = CFG.total // CFG.window
    return np.minimum(env_steps // CFG.window, n - 1).astype(int)


def windowed_S(ep: dict) -> np.ndarray:
    """(50,) mean stages_cleared over the episodes ending in each 100k window (step 08a per_window)."""
    k, n = window_index(ep['env_steps']), CFG.total // CFG.window
    with np.errstate(invalid='ignore'):  # a window with no episode ending in it is NaN: a gap, not a 0
        return np.bincount(k, ep['stages_cleared'], n) / np.bincount(k, minlength=n)


def windowed_median(u: dict, column: str) -> np.ndarray:
    """(50,) median of one updates.csv column over the update rows in each 100k window."""
    k = window_index(u['env_steps'])
    return np.array([np.median(u[column][k == i]) for i in range(CFG.total // CFG.window)])


def window_hours(u: dict) -> np.ndarray:
    """(50,) wall-clock hours at each window centre. steps_per_s is the average since the start
    (src/pqn.py train_pqn), so elapsed seconds = env_steps / steps_per_s."""
    return np.interp(centres(), u['env_steps'], u['env_steps'] / u['steps_per_s']) / 3600


def centres() -> np.ndarray:
    return (np.arange(CFG.total // CFG.window) + 0.5) * CFG.window


def band(per_seed: list) -> tuple:
    """List of (n,) arrays, one per seed -> (mean, min, max), each (n,). With 3 seeds we show the range."""
    a = np.vstack(per_seed)
    return a.mean(axis=0), a.min(axis=0), a.max(axis=0)


def setup_style() -> None:
    """rcParams for a 16.6 cm wide figure: sans font, top/right spines off,
    frameless legend, TrueType fonts embedded in the PDF."""
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                         'font.size': CFG.font_pt, 'axes.linewidth': 0.8, 'axes.spines.top': False,
                         'axes.spines.right': False, 'legend.frameon': False, 'lines.linewidth': 1.4,
                         'lines.markersize': 3.5, 'pdf.fonttype': 42, 'text.color': PALETTE['Ink'],
                         'axes.labelcolor': PALETTE['Ink'], 'xtick.color': PALETTE['Ink'],
                         'ytick.color': PALETTE['Ink'], 'axes.edgecolor': PALETTE['Ink']})
    print('font used:', Path(font_manager.findfont(font_manager.FontProperties(family=['sans-serif']))).name)


def plot_band(ax, x, per_seed: list, cond: str, label: str | None = None, first_marker: int = 0) -> None:
    """Mean line (markers every 5th window, from `first_marker`) and min-max band over seeds. `label` overrides
    the palette label; staggering `first_marker` keeps the markers of overlapping curves apart."""
    default_label, color, ls, marker = STYLE[cond]
    label = label or default_label
    mean, lo, hi = band(per_seed)
    ax.fill_between(x, lo, hi, color=color, alpha=0.18, linewidth=0)
    ax.plot(x, mean, color=color, ls=ls, marker=marker, markevery=(first_marker, 5), label=label)


def pending(ax, what: str) -> None:
    ax.set_axis_off()
    ax.text(0.5, 0.5, f'data pending:\n{what}', ha='center', va='center', color=PALETTE['LightGrey'],
            transform=ax.transAxes)


def curves_S(ax, data: dict, conds: tuple) -> None:
    for c in conds:
        if data.get(c):
            plot_band(ax, centres() / 1e6, [windowed_S(r['episodes']) for r in data[c]], c)
    ax.set(xlabel='environment steps (millions)', ylabel='stages cleared\nper episode')


def legend_below(fig, axes, ncol: int | None) -> None:
    """One frameless legend under all panels; `ncol` None = one row. A label drawn in several panels keeps its
    first handle, so Fig. 1's legend shows the curve of panel (a), not the error bar of panel (b)."""
    handles = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    if handles:
        fig.legend(handles.values(), handles.keys(), loc='lower center', ncol=ncol or len(handles),
                   borderaxespad=0.2, columnspacing=1.5)


def save(fig, axes, name: str, fig_dir: Path, preview_dir: Path, ncol: int | None = None,
         legend_space: float = 0.1) -> None:
    """Panel letters, the legend below (in the bottom `legend_space` of the figure), then PDF + PNG preview."""
    for ax, letter in zip(axes, 'abc'):  # panel letter above the left spine, clear of the y label
        ax.set_title(f'({letter})', loc='left', fontweight='bold', fontsize=CFG.font_pt, pad=3)
    legend_below(fig, axes, ncol)
    fig.tight_layout(rect=(0, legend_space, 1, 1), pad=0.4)
    fig_dir.mkdir(parents=True, exist_ok=True), preview_dir.mkdir(parents=True, exist_ok=True)
    # No CreationDate: matplotlib stamps the build time into each PDF, so a rebuild from the same data would
    # otherwise differ in bytes (step 14: committed figures must rebuild byte-identically).
    fig.savefig(fig_dir / f'{name}.pdf', metadata={'CreationDate': None})
    fig.savefig(preview_dir / f'{name}.png', dpi=300)
    plt.close(fig)


def heldout_curves(summary_csv: Path) -> tuple[dict, float]:
    """summary.csv (one row per condition, seed, checkpoint) -> ({cond: (steps (n,), [max_x_mean (n,) per seed])},
    the random policy's max_x_mean). Each seed value is already that seed's 10-episode mean; every seed of a
    condition must have the same checkpoint steps, so the seed mean is taken at matching steps."""
    with summary_csv.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    (random,) = [float(r['max_x_mean']) for r in rows if r['condition'] == 'random']
    curves = {}
    for c in FIG1B:
        per_seed = [{int(r['checkpoint_env_steps']): float(r['max_x_mean']) for r in rows
                     if r['condition'] == c and r['seed'] == str(s)} for s in CFG.seeds]
        assert all(per_seed), f'{c}: a seed has no held-out rows in {summary_csv}'
        steps = sorted(per_seed[0])
        assert all(sorted(d) == steps for d in per_seed), f'{c}: seeds were evaluated at different steps'
        curves[c] = (np.array(steps), [np.array([d[k] for k in steps]) for d in per_seed])
    return curves, random


def heldout_panel(ax, summary_csv: Path) -> None:
    """Held-out 2-1 max_x vs checkpoint env steps: mean over seeds with the min-max band; a condition with only
    its final checkpoint is a point with a min-max bar; the random policy is a horizontal reference line."""
    curves, random = heldout_curves(summary_csv)
    for c, (steps, per_seed) in curves.items():
        if len(steps) == 1:
            label, color, _, marker = STYLE[c]
            mean, lo, hi = band(per_seed)
            ax.errorbar(steps / 1e6, mean, yerr=[mean - lo, hi - mean], color=color, marker=marker, ls='none',
                        capsize=2, label=label)
        else:
            plot_band(ax, steps / 1e6, per_seed, c)
    ax.axhline(random, **RANDOM_STYLE, label='random policy')
    ax.set(xlabel='environment steps (millions)', ylabel='max x-position on 2-1 (pixels)')


def fig1(data: dict, fig_dir: Path, preview_dir: Path, heldout: Path = HELDOUT) -> None:
    """(a) training S, pqn vs ddqn and ddqn_g099 (FIG1A). (b) held-out 2-1 max_x (heldout_panel)."""
    fig, axes = plt.subplots(1, 2, figsize=(CFG.width_cm * CM, 5.5 * CM))
    curves_S(axes[0], data, FIG1A)
    heldout_panel(axes[1], heldout)
    save(fig, axes, 'fig1_results', fig_dir, preview_dir)


def fig2(data: dict, fig_dir: Path, preview_dir: Path) -> None:
    """(a) S, pqn vs pqn_noln. (b) median pre-clip gradient norm per window, log scale."""
    fig, axes = plt.subplots(1, 2, figsize=(CFG.width_cm * CM, 5.0 * CM))
    curves_S(axes[0], data, ('pqn', 'pqn_noln'))
    for c in ('pqn', 'pqn_noln'):
        if data.get(c):  # log axis: keep only positive medians (a norm of 0 cannot be drawn)
            meds = [np.where(m > 0, m, np.nan) for m in (windowed_median(r['updates'], 'grad_norm') for r in data[c])]
            plot_band(axes[1], centres() / 1e6, meds, c)
    axes[1].set(yscale='log', xlabel='environment steps (millions)', ylabel='gradient norm (pre-clip)')
    axes[1].yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))  # ticks 5, 10, 20, 50: plain numbers
    axes[1].yaxis.set_major_formatter(ScalarFormatter()), axes[1].yaxis.set_minor_formatter(NullFormatter())
    save(fig, axes, 'fig2_ablation', fig_dir, preview_dir)


def fig3(data: dict, fig_dir: Path, preview_dir: Path) -> None:
    """(a) final S vs lambda. (b) final S per LayerNorm placement. (c) S vs wall-clock hours for E = 2, 4, 8."""
    fig, axes = plt.subplots(1, 3, figsize=(CFG.width_cm * CM, 5.0 * CM))
    lams = [c for c in LAMBDA if data.get(c)]
    xs, means = [LAMBDA[c] for c in lams], [np.mean([final_S(r['episodes']) for r in data[c]]) for c in lams]
    _, sweep_color, sweep_ls, _ = STYLE['pqn_lambda0']  # all lambda arms share Gold, dash-dot
    axes[0].plot(xs, means, color=sweep_color, ls=sweep_ls, marker='D', label=r'PQN, $\lambda$ sweep (mean of 3 seeds)')
    for c, x in zip(lams, xs):
        seeds = [final_S(r['episodes']) for r in data[c]]
        axes[0].scatter([x] * len(seeds), seeds, s=8, color=STYLE[c][1], alpha=0.5, linewidths=0, zorder=3)
    if 'pqn' in lams:  # the method's lambda, highlighted
        axes[0].plot([0.65], [means[lams.index('pqn')]], marker='o', ms=8, mfc='none', mew=1.2, ls='none',
                     color=STYLE['pqn'][1], label=r'$\lambda$ = 0.65, PQN (method)')
    axes[0].set(xlabel=r'$\lambda$', ylabel='final S\n(stages per episode)')
    order = [c for c in ('pqn_noln', 'pqn_ln_conv', 'pqn_ln_dense', 'pqn') if data.get(c)]
    names = {'pqn_noln': 'none', 'pqn_ln_conv': 'conv.\nonly', 'pqn_ln_dense': 'dense\nonly', 'pqn': 'all\n(PQN)'}
    for i, c in enumerate(order):
        seeds = [final_S(r['episodes']) for r in data[c]]
        axes[1].bar(i, np.mean(seeds), color=STYLE[c][1], edgecolor=PALETTE['Ink'], linewidth=0.8, hatch=HATCH[c])
        axes[1].scatter([i] * len(seeds), seeds, s=8, color=PALETTE['Ink'], zorder=3)
    axes[1].set(xticks=range(len(order)), xticklabels=[names[c] for c in order], xlabel='LayerNorm placement',
                ylabel='final S\n(stages per episode)')
    epochs = [c for c in ('pqn_epochs2', 'pqn_epochs4', 'pqn') if data.get(c)]
    if epochs == ['pqn']:
        pending(axes[2], 'E = 2, 4 runs (var_epochs export)')
    for i, c in enumerate(epochs if epochs != ['pqn'] else []):
        hours = np.mean([window_hours(r['updates']) for r in data[c]], axis=0)  # x: mean over seeds
        label = 'PQN (method), E = 8 epochs' if c == 'pqn' else None
        plot_band(axes[2], hours, [windowed_S(r['episodes']) for r in data[c]], c, label, first_marker=2 * i)
        axes[2].set(xlabel='wall-clock time (hours)', ylabel='S\n(stages per episode)')
    save(fig, axes, 'fig3_variations', fig_dir, preview_dir, ncol=3, legend_space=0.2)


def check_table(data: dict, reference: dict) -> None:
    """Per plotted run: last-window S and final S next to the reference final S. Raises on a mismatch."""
    print(f'{"condition":<15}{"seed":>5}{"last window S":>15}{"final S":>10}{"reference":>11}  ok')
    bad = []
    for c, runs in data.items():
        for s, r in zip(CFG.seeds, runs or []):
            last, final = windowed_S(r['episodes'])[-1], final_S(r['episodes'])
            ref = reference.get(c, (None,) * len(CFG.seeds))[s]
            ok = '-' if ref is None else ('yes' if abs(final - ref) <= CFG.tolerance else 'NO')
            print(f'{c:<15}{s:>5}{last:>15.4f}{final:>10.4f}{"" if ref is None else f"{ref:.4f}":>11}  {ok}')
            bad += [(c, s)] if ok == 'NO' else []
    if bad:
        raise ValueError(f'final S differs from the reference for {bad}')


def main(data_dir: Path = REPO / 'results' / 'data', fig_dir: Path = REPO / 'report' / 'figures',
         preview_dir: Path = REPO / 'results' / 'figures', reference: dict = REFERENCE_S,
         heldout: Path = HELDOUT) -> None:
    setup_style()
    data = {c: load_condition(c, data_dir) for c in PATHS}
    fig1(data, fig_dir, preview_dir, heldout)
    for make in (fig2, fig3):
        make(data, fig_dir, preview_dir)
    check_table(data, reference)


if __name__ == '__main__':
    main()

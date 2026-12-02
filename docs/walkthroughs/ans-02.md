# ans-02: the figure pipeline

## Big picture

`scripts/make_figures.py` reads the exported training logs in `results/data/` and writes the three report
figures:
- `report/figures/fig1_results.pdf`, `fig2_ablation.pdf` and `fig3_variations.pdf`, which `main.tex` picks
  up through `\figslot`;
- a 300 dpi PNG preview of each in `results/figures/`.

It then prints a check table that compares every plotted run's final S with a reference value. A mismatch
stops the script. A condition whose CSVs are not exported yet is skipped with a one-line warning, and its
panel shows "data pending".

Run: `PYTHONPATH="starter:." python scripts/make_figures.py` (on Windows, use `;` instead of `:`). It takes
about 4 s.

## Style: why it departs from the task file

Ans follows the figure conventions of NeurIPS/ICLR papers, as captured by the figures4papers house style
(github.com/ChenLiu-1996/figures4papers). That is why these figures do **not** use the Sage/Rose/Ochre
palette and the serif font listed in `ans.md`:
- **Font:** a sans-serif font (Arial, then Helvetica, then DejaVu Sans) at 8 pt, embedded as TrueType
  (`pdf.fonttype 42`). This is the usual choice for figure text in ML papers, even under a serif body
  font.
- **Palette:** dark blue for the method, strong red for the ablation, grey for the baseline, and the accent
  colors (violet, green, teal) for the three variations. A saturated blue/red pair stays distinct where Sage
  and Dusty Rose were hard to tell apart.
- **Layout:** top and right spines off, no grid, no titles. Panel letters (a), (b), (c) sit above each
  panel. One frameless legend runs below the panels. Every condition has its own line style and marker as
  well as its color, so the figures read in grayscale. Measured values are drawn as markers on lines
  (`markevery=5` on the 50-window curves). There is no forced y-floor, except that bars start at 0, which
  bars must.
- **Kept from the task file:** the sizes (full text width = 21 − 2 × 2.2 = 16.6 cm; heights 5.5 / 5 / 5 cm),
  the min–max band over 3 seeds, and a log axis for the gradient norm.

`report/palette.md` still defines the report's own colors (headings, claimbox). Only the figures use the
figure palette. Omar should decide whether the report's LaTeX colors should follow.

## scripts/palette.py

- `PALETTE`: the figures4papers colors, plus two of its greys for text (`ink`) and the baseline.
- `STYLE`: condition id → (legend label, color, line style, marker), with one entry for each of the 12 ids
  in `docs/conditions.md`. Variations share one color per experiment and differ by marker.

## scripts/make_figures.py, in reading order

- **`FigConfig`**: the constants in one place (CLAUDE.md rule): the 5M budget, the 500k final window, the
  100k curve window, seeds, figure width, font size, and the check tolerance (5e-5, because 08a reports
  4 decimals).
- **`PATHS`**: condition id → folder under `results/data/`, copied from the "runs/ path" column of
  `docs/conditions.md`. **`LAMBDA`**: condition id → λ, for Fig. 3a. **`REFERENCE_S`**: step 08a's final
  S values, the only reference that exists today. In ans-04 it is replaced by `criteria.csv`.
- **`read_csv_gz`**: reads only the needed numeric columns of a gzipped CSV with `numpy.genfromtxt`. There
  is no pandas (CLAUDE.md).
- **`load_condition`**: all 3 seeds or nothing, so a curve is never drawn from 2 seeds by accident.
- **`final_S`**: the pre-registered S. The mean of `stages_cleared` over episodes whose end step lies in
  (E − 500k, E].
- **`window_index` / `windowed_S`**: the curve points. Episode i goes into window
  k = min(env_steps // 100k, 49), exactly as step 08a's `per_window`. The mean per window is computed with
  two `np.bincount` calls (sum / count). A window with no episodes becomes NaN, a gap in the curve, rather
  than a false 0.
- **`windowed_median`**: the median pre-clip gradient norm per window (Fig. 2b). A median, not a mean, so
  one huge spike does not move the point.
- **`window_hours`**: wall-clock hours at each window centre. `steps_per_s` in `updates.csv` is the average
  since the run started (`src/pqn.py` line 258), so elapsed seconds = env_steps / steps_per_s. Check: for
  `pqn` seed 0, 5,000,192 / 996.2 = 5019 s, the `wall_clock_s` in its `summary.json`.
- **`band`**: mean, min and max over seeds. With 3 seeds, a ± std band would be a 2-degree-of-freedom
  estimate presented as if it were precise. The min–max range shows exactly what we saw.
- **`setup_style`**: the rcParams above. It prints the font actually used (`arial.ttf` here).
- **`plot_band`, `pending`, `curves_S`, `legend_below`, `save`**: small drawing helpers. `save` writes the
  PDF and the PNG.
- **`fig1`**: (a) S per window, `pqn` vs `ddqn`. (b) is a placeholder until `results/heldout/summary.csv`
  exists (Muhammet, Thursday).
- **`fig2`**: (a) S, `pqn` vs `pqn_noln`. (b) median gradient norm, log axis with plain tick labels
  5 / 10 / 20 / 50. Non-positive values are dropped, because a log axis cannot show them.
- **`fig3`**:
  - (a) final S against λ. Seeds are faint dots, the mean is a line, and λ = 0.65 (`pqn`) has a blue
    ring.
  - (b) final S per LayerNorm placement in the order none / conv / dense / all: the mean as a bar, seeds
    as dots. "conv" is hatched so it differs from "dense" in grayscale.
  - (c) S against wall-clock hours for E = 2, 4, 8. The x value is the seeds' mean time at each window.
    This axis is descriptive only (pre-registration §g).
- **`check_table`**: for every plotted run, prints the last-window S, the final S and the reference, then
  raises `ValueError` if any final S differs by more than 5e-5.
- **`main`**: the paths are arguments, so the test can point the whole pipeline at a temporary folder.

## tests/test_figures.py

- `test_style_table`: every condition id in `docs/conditions.md` has a style and a path; all colors come
  from `PALETTE`; no two conditions look identical.
- `test_runs_on_synthetic_csv`: writes tiny logs for `pqn` (seeds clear 1, 1, 2 stages), `pqn_noln` (0) and
  `pqn_epochs2` (0.5). It runs `main`, which draws Fig. 3c as well, and checks that the three PDFs and PNGs
  exist. Final S must be exactly 1, 1, 2. The hours at the last window centre must be
  4,950,000 / 1000 / 3600. A wrong reference must raise.

## What the drafts show (from the data on main)

- Fig. 2a: LN-on leads from about 0.7M and climbs again after 3M; LN-off plateaus near 0.85. Fig. 2b: the
  gradient norm without LN stays about 3× higher (25–45 against 6–13). This agrees with step 08a.
- Fig. 1a shows only `pqn` until `cand5m_ddqn` is exported. Fig. 3 is pending on main. A local preview with
  Abdou's and Selim's branch data (not committed) drew 3a and 3b correctly. All 12 λ-sweep S values equal
  Abdou's `lambda_sweep_scores.csv` to 4 decimals.

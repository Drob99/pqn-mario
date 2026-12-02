# ans-01: plan for the figure pipeline (no code)

## Big picture

Every result the group reports reaches the reader through three figures: Fig. 1 (method vs. baseline, §4),
Fig. 2 (LayerNorm ablation, §5) and Fig. 3 (the three variations, §7). One script,
`scripts/make_figures.py`, will rebuild all three from the CSVs in git. A teammate without Ibex can then
check every curve, and a late run only means running the script again.

This step only collects facts and writes the plan. It sets up the environment, lists the inputs, pins down
the definition of S, checks the fonts, and fixes the functions for ans-02.

## 1. Environment

- `.venv/` (git-ignored), made with `py -3.14 -m venv .venv`.
- Installed: `numpy==2.3.5` and `matplotlib==3.11.2`, both as pinned in `requirements.lock.txt`. Also
  `torch==2.14.1` from the CPU index (https://download.pytorch.org/whl/cpu), which ans-02b needs.
- No pandas and no seaborn. CSVs are read with `numpy.genfromtxt` on `gzip.open(...)`.
- **Deviation.** The pin is Python 3.13, which this laptop does not have; it has 3.12 and 3.14. I used
  3.14. All three packages install and import at their pinned versions:
  `3.14.5 2.3.5 3.11.2 2.14.1+cpu`.

## 2. The inputs

### What is in `results/` on `main` (5b2d4bc)

All logs are `results/data/<experiment>/<arm>/<seed>/{episodes,updates}.csv.gz`, written by
`scripts/export_data.py`.

| file | columns | rows (seeds 0 / 1 / 2) |
|---|---|---|
| `cand5m_pqn/ln_on/<s>/episodes.csv.gz` (`pqn`) | env_steps, env, return, length, lives_lost, max_x, furthest_stage, stages_cleared, end | 11474 / 11231 / 11219 |
| `cand5m_pqn/ln_on/<s>/updates.csv.gz` | env_steps, td_loss, grad_norm, q_abs_mean, q_abs_max, q_abs_max_ratio, q_abs_max_raw, q_bound_raw, epsilon, steps_per_s | 9766 each (one row per 512-step rollout) |
| `cand5m_pqn/ln_off/<s>/episodes.csv.gz` (`pqn_noln`) | as above | 12742 / 13301 / 13005 |
| `cand5m_pqn/ln_off/<s>/updates.csv.gz` | as above | 9766 each |

`main` also has older runs that no figure uses: `pqn_smoke`, `pqn_diag`, `pqn_mario` and `pqn_stress`
(1M steps, 1–2 seeds), and `ddqn_ref` and `ddqn_explore_go` (2 seeds). There are also three small benchmark
CSVs in `results/smoke/`.

### Not on `main` yet

| needed for | condition / file | where it is now |
|---|---|---|
| Fig. 1a, 1b | `ddqn` = `cand5m_ddqn` | finished 1 Dec 23:10 on Ibex; **not exported** (`export_data.py` already lists it, so Omar only needs to re-run the export) |
| Fig. 1b | `results/heldout/summary.csv` | Muhammet, Thu ~15:30 |
| Fig. 3a | `pqn_lambda035/050/090/100` | branch `abdou/lambda-sweep` (exported CSVs + `results/analysis/lambda_sweep_{scores,verdicts}.csv`), not merged |
| Fig. 3a | `pqn_lambda0` = `var_lambda/lam0` | finished on Ibex; not exported on any branch |
| Fig. 3b | `pqn_ln_dense`, `pqn_ln_conv` = `var_lnplace/*` | branch `selim/ln-placement`, not merged |
| Fig. 3c | `pqn_epochs2`, `pqn_epochs4` = `var_epochs/e2,e4` | finished on Ibex; not exported, and `var_epochs` is not in `EXPERIMENTS` |
| check table | `results/analysis/criteria.csv`, `diagnostics.csv` | Abdou, Thu ~16:30 |

So ans-02 can draw **Fig. 2 (both panels) completely**, plus `pqn` alone in Fig. 1a. Everything else skips
with a warning until it lands, as `ans.md` asks.

### Which file and column feeds each panel

| panel | x | y | source |
|---|---|---|---|
| 1a | window centre, env steps (M) | S per 100k window, mean line + min–max band over seeds | `episodes.csv.gz`: `env_steps`, `stages_cleared`; arms `pqn`, `ddqn` |
| 1b | checkpoint env steps (M) | held-out 2-1 mean `max_x`; random reference as a line; completion rate printed at the last point | `results/heldout/summary.csv` (columns not known yet) |
| 2a | as 1a | as 1a | `pqn`, `pqn_noln` |
| 2b | window centre (M) | median pre-clip `grad_norm` per 100k window, log y | `updates.csv.gz`: `env_steps`, `grad_norm` |
| 3a | λ ∈ {0, .35, .5, .65, .9, 1} | final S (last 500k), seeds as dots, mean as a line; λ = 0.65 highlighted | `episodes.csv.gz` of `pqn_lambda*` + `pqn` (λ = 0.65) |
| 3b | arm: none / conv / dense / all | final S, seeds as dots, mean as a bar | `pqn_noln`, `pqn_ln_conv`, `pqn_ln_dense`, `pqn` |
| 3c | wall-clock hours | S per 100k window, mean line + min–max band, E = 2 / 4 / 8 | `episodes.csv.gz` for S; `updates.csv.gz` `steps_per_s` for time |

### The definition of S (from step 08a)

Step 08a computed S in `scripts/analyse_cand5m.py` (`facts`, `per_window`). The definition is frozen in
`docs/preregistration.md`, "Definitions".

- **Final S of a run:** the mean of `stages_cleared` over the training episodes whose **end** env step lies
  in (E − 500k, E], where E is the run's last logged env step. These are training episodes (ε = 0.05,
  starting at 1-1). Episodes from all 16 envs count, and every episode has the same weight.
- **S per window (the curves):** episode i belongs to window k = min(env_steps_i // 100,000, 49). The value
  for window k is the mean of `stages_cleared` over the episodes in it. The last window also takes the
  episodes that end just past 5M (E = 5,000,192). I plot each value at the window centre,
  (k + 0.5) × 100k.
- **Check that I read it right.** I recomputed the final S from the exported CSVs with numpy and got
  1.2404 / 1.2826 / 1.2706 (811 / 789 / 787 episodes) for `pqn` and 0.8922 / 0.8616 / 0.8323 for
  `pqn_noln`. That equals step 08a to 4 decimals, so the figures will use the same definition.

### Wall-clock time for Fig. 3c

`src/pqn.py` line 258 logs `steps_per_s = env_steps / (perf_counter() − t0)`. That is the **average speed
since the start**, not the speed of the last rollout. So the elapsed time at each row of `updates.csv` is
exactly `env_steps / steps_per_s`. Check on `pqn` seed 0: 5,000,192 / 996.2 = 5019 s, which equals
`wall_clock_s` in its `summary.json`. A window's time is the time of its last update row. The plan:
interpolate each run onto the window centres, then take the mean and min–max over seeds at each window.
The pre-registration (§g) asks for the node and GPU type next to each curve. I take those from
`summary.json` (`host`, plus a GPU field if the run has one), and they go in the caption.

## 3. Fonts

`matplotlib.font_manager` finds **no Libertinus and no XCharter** on this laptop. MiKTeX ships Libertinus
only as Type 1 for pdfLaTeX, which matplotlib cannot use. Serif fonts found: DejaVu Serif, Times New Roman,
Georgia, Cambria. Plan: the font list is `["Libertinus Serif", "XCharter", "DejaVu Serif"]`, and the script
prints which one it used. On this laptop that is **DejaVu Serif**, and I will say so in the status report.
The option is to install the Libertinus OTF (SIL OFL licence) into `~/AppData/Local/Microsoft/Windows/Fonts`.
That is not a Python dependency, but I will ask before doing it.

## 4. Style: what I take from where

Two style sources apply: the group's spec in `ans.md` and `report/palette.md`, and my figure skill
(scientific-figure-making, plus my own rules).

| from | rule |
|---|---|
| group (fixed, tested) | palette hex values and line style per condition; serif 9 pt to match the report; no titles inside figures; min–max band over 3 seeds; sizes (full text width = 21 − 2 × 2.2 = **16.6 cm**; heights 5.5 / 5 / 5 cm) |
| skill | top/right spines off; frameless legend; vector PDF + a 300 dpi PNG preview; `tight_layout`; non-interactive `Agg` backend; `fill_between` for bands |
| my rules | measured values drawn as markers + lines (on curves with 50 windows, `markevery` puts a marker every 5th window so the line stays readable); legend **below** the axes; no fixed y-floors (no `ylim=(0, …)` as in 08a's plot); the log-scale grad-norm panel leaves out non-positive values |

**Where the two differ, the group spec wins in these figures.** The skill's blue/green/red palette and
sans-serif font would clash with the report's Libertinus text and the colors that the tables and claimbox
use, and `tests/test_figures.py` must check the palette against `report/palette.md`.

## 5. Plan for ans-02

**`scripts/palette.py`** (about 30 lines): `COLORS` (name → hex, the 9 entries of `report/palette.md`),
`STYLE` (condition id → color, linestyle, marker) and `read_palette_md(path)` for the test.

**`scripts/make_figures.py`** (about 170 lines), one short function each:

| function | input → output |
|---|---|
| `load_condition(cond)` | condition id → list of per-seed dicts of numpy arrays (`episodes`, `updates`, `summary`), or `None` plus a warning if any seed's CSV is missing. A dict maps condition id → `results/data/` path. |
| `final_S(ep)` | one run's episodes → S over (E − 500k, E] (the step 08a definition) |
| `windowed_S(ep)` | one run's episodes → array (50,) of S per 100k window |
| `windowed_median(u, col)` | one run's updates → array (50,), median of `col` per window (Fig. 2b) |
| `window_hours(u)` | one run's updates → array (50,), wall-clock hours at each window's end (Fig. 3c) |
| `band(runs)` | list of (50,) arrays → mean, min, max over seeds |
| `setup_style()` | rcParams: serif font list, 9 pt, spines, grid, PDF font type 42; prints the font used |
| `fig1(data)`, `fig2(data)`, `fig3(data)` | one figure each; missing arms skip, and a missing panel shows a "data pending" note |
| `check_table(data)` | prints, per plotted line, its last-window value and final S per seed next to the reference value; any mismatch above 5e-4 raises `ValueError` |
| `main()` | load everything, draw, save `report/figures/figN_*.pdf` + `results/figures/figN_*.png` previews, print the check table |

**Check table, reference values.** Until `criteria.csv` and `summary.csv` exist, the only references are the
step 08a S values, hardcoded once with a comment citing step 08a. When `criteria.csv` lands (ans-04), it
replaces them.

**`tests/test_figures.py`** (plain `assert` functions, run with `python tests/test_figures.py`; pytest is
not pinned):
1. `test_palette_matches_md`: every `Name #HEX` line of `report/palette.md` equals `palette.COLORS`, both
   ways.
2. `test_runs_on_synthetic_csv`: write a tiny `episodes.csv.gz` / `updates.csv.gz` (3 seeds × a few hundred
   rows, known S values) into a temporary directory, point the loader at it, run `main()`, and check that
   the three PDFs exist and that `final_S` returns the known value.

**How ans-02 will be verified:** S equals step 08a in the check table; the test passes; I look at each
PNG preview myself.

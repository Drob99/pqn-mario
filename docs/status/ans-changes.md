# Ans: change log for Omar to verify

One entry per step, newest first. Each entry lists every file added or changed, what changed in it, and
what to check. Every file is new unless it is marked "changed". **No file outside Ans's list in the task
file has been touched:** nothing in `starter/`, `src/`, `report/*.tex`, `docs/conditions.md`, `PROJECT_LOG.md`
or `CLAUDE.md`. `git diff --stat 0caf77d -- starter/` is empty after every step.

Branches and PRs:
- `ans/figures` → PR #1 "ans: update-count test" (base `main`): ans-01, ans-02b.
- `ans/figure-pipeline` → PR #2 "ans: figure pipeline" (base `ans/figures`, so merge #1 first): ans-02 and
  this file.

---

## ans-02: figure pipeline (commit 1e37c36, PR #2)

| file | what it is / what changed | how to verify |
|---|---|---|
| `scripts/palette.py` | Figure palette (figures4papers house style, NeurIPS/ICLR convention) and `STYLE`: condition id → label, color, line style, marker, for all 12 ids in `docs/conditions.md` | `python tests/test_figures.py`, test 1 |
| `scripts/make_figures.py` | Loads `results/data/<path>/<seed>/{episodes,updates}.csv.gz`, computes S exactly as step 08a, draws Fig. 1–3, prints the check table and raises on a mismatch. Missing conditions are skipped with a warning. | `PYTHONPATH="starter:." python scripts/make_figures.py`: the check table must show `yes` for pqn 1.2404 / 1.2826 / 1.2706 and pqn_noln 0.8922 / 0.8616 / 0.8323 |
| `tests/test_figures.py` | (1) the style table covers `docs/conditions.md`; (2) a full run on synthetic CSVs gives exact S values, draws Fig. 3c, and raises on a wrong reference | prints `FIGURE_TESTS_OK` |
| `report/figures/fig1_results.pdf`, `fig2_ablation.pdf`, `fig3_variations.pdf` | Draft figures from the data on `main` (Fig. 1a: PQN only; Fig. 1b and 3: "data pending") | `main.tex` now includes them instead of the placeholder boxes |
| `results/figures/*.png` | 300 dpi previews of the same figures | open them and look |
| `docs/walkthroughs/ans-02.md` | Line-by-line explanation, and the style decision with its reasons | read |
| `docs/status/ans-02.md` | Status report | read |

**Decisions to confirm:**
- The figures use NeurIPS/ICLR figure conventions (sans-serif 8 pt, blue/red/grey palette), not the
  Sage/serif spec in `ans.md`. Sizes and min–max bands are as specified. `report/palette.md` is unchanged.
- `PATHS` in `make_figures.py` is copied from the "runs/ path" column of `docs/conditions.md`. If an export
  uses another folder name, change it there.

**Waiting on:** exports of `cand5m_ddqn`, `var_lambda/lam0` and `var_epochs/{e2,e4}`, and merges of
`abdou/lambda-sweep` and `selim/ln-placement`. A local preview with those branches drew Fig. 3a/3b. The 12
λ-sweep S values equal Abdou's `lambda_sweep_scores.csv` to 4 decimals.

---

## ans-02b: update-count test (commit 8d8fe36, PR #1)

| file | what it is / what changed | how to verify |
|---|---|---|
| `tests/test_update_count.py` | Runs one `PQNAgent.update` on a synthetic 512-transition rollout with the real `CONFIGS` (E = 2, 4, 8), on CPU. It counts `optimizer.step` calls with a wrapper and checks that every transition is used once per epoch. It also checks that the agent stores no rollout. `src/pqn.py` is unchanged. | `PYTHONPATH="starter:." python tests/test_update_count.py` prints 8 / 16 / 32 steps and `UPDATE_COUNT_TESTS_OK` |
| `docs/walkthroughs/ans-02b.md` | How one update phase works, with shapes (32 × 16 → 512 → 4 × 128) | read |
| `docs/status/ans-02b.md` | Status report, including the negative check (E = 3 mislabelled → fails with 12 ≠ 8) | read |

---

## ans-01: plan (commit a554db7, PR #1)

| file | what it is / what changed | how to verify |
|---|---|---|
| `docs/walkthroughs/ans-01.md` | CSV inventory, which file feeds each panel, the S definition (reproduced to 4 decimals), wall-clock from `steps_per_s`, fonts, the plan for ans-02 | read |
| `docs/status/ans-01.md` | Status report and questions for Omar | read |

Note: §4 of `ans-01.md` planned to keep the group palette. That was changed in ans-02 (see above).

---

## Local only (not in git)

- `.venv/`: Python 3.13.17 with the pinned numpy 2.3.5, matplotlib 3.11.2, torch 2.14.1+cpu, gymnasium
  1.4.0 and the course `nes_py` wheel. It is git-ignored.
- `CLAUDE.md`: copied into the repo root. It is git-ignored and was never added.

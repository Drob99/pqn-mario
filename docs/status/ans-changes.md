# Ans: change log for Omar to verify

One entry per step, newest first. Each entry lists every file added or changed, what changed in it, and
what to check. Every file is new unless it is marked "changed". **No file outside Ans's list in the task
file has been touched:** nothing in `starter/`, `src/`, `report/*.tex`, `docs/conditions.md`, `PROJECT_LOG.md`
or `CLAUDE.md`. `git diff --stat 0caf77d -- starter/` is empty after every step.

Branches and PRs (stacked; merge in this order):
- `ans/figures` → PR #1 "ans: update-count test" (base `main`): ans-01, ans-02b.
- `ans/figure-pipeline` → PR #2 "ans: figure pipeline" (base `ans/figures`): ans-02 and this file.
- `ans/claims` → PR #3 "ans: claims table draft" (base `ans/figure-pipeline`): ans-03.

---

## Open questions for Omar (please answer here or on WhatsApp)

I do not guess on these. Each one blocks or changes a specific line, named in brackets.

- **Q1. Exports** [Fig. 1a, Fig. 3, Table 3 rows 1–2]. Can you run `scripts/export_data.py` for
  `cand5m_ddqn`, `var_lambda/lam0` and `var_epochs/{e2,e4}`? `var_epochs` and `var_lambda` must be added to
  `EXPERIMENTS`; Abdou's branch adds `var_lambda`. Please also merge `abdou/lambda-sweep` and
  `selim/ln-placement`. Until then those panels show "data pending".
- **Q2. DDQN speed for the speed claim** [Table 3 row 1]. Which DDQN speed is the reference? The options are
  `cand5m_ddqn` at 5M (its `summary.json` is not in the repo yet), `ddqn_ref` at 1M (128–131 env steps/s),
  or the step 02a benchmark (155.8). Which nodes did `cand5m_ddqn` run on? A different node type changes
  the ratio.
- **Q3. Speed basis** [row 1]. Is it OK to quote the range 5.5–11×? 5.5× is our method (E = 8, 5M) against
  the fastest DDQN number, and 11× is E = 2 at 1M against the slowest. Or would you rather quote only the
  method at 5M against `cand5m_ddqn`, which would be one honest number?
- **Q4. Row 2 at 5M** [row 2]. The row now uses the 1M smoke evidence (the Table-5 schedule never cleared
  1-1). Once Fig. 1a has DDQN at 5M, should the row show the 5M result instead, or both?
- **Q5. Hyperparameter table number** [row 4]. The repo calls the paper's Atari hyperparameter table
  "Table 5". From the HTML I could confirm only that it is in Appendix E. Is it Table 5 in the PDF you use?
- **Q6. Figure style** [all figures]. I follow NeurIPS/ICLR figure conventions (sans font, blue/red/grey
  palette), not the Sage/serif spec in my task file. OK? Should `report/palette.md` change to match, or
  stay as it is for the LaTeX colors?

## Open questions for Abdou, Muhammet and Selim (shared in the group chat, 2026-12-02)

**Abdou**
- **Q7. `results/analysis/criteria.csv`** [check table, Table 3 rows 6–7]. What are its columns, and is it
  still due Thu ~16:30?
- **Q8. λ = 0** [Fig. 3a]. `lambda_sweep_scores.csv` has no S values for `pqn_lambda0`. Will λ = 0 be exported
  and included? Fig. 3a now starts at λ = 0.35.
- **Q9. λ verdicts** [Table 3 row 6]. Are the verdicts in `lambda_sweep_verdicts.csv` final, so I can quote
  them? My S values match `lambda_sweep_scores.csv` to 4 decimals.
- **Q10. `diagnostics.csv`** [Table 3 row 3]. Which columns will it have? I need something that shows why no
  run diverged without LN, for example max|Q| or activation norms per condition.

**Muhammet**
- **Q11. `results/heldout/summary.csv`** [Fig. 1b]. What are its exact columns? I need, for `pqn` and `ddqn`:
  condition, seed, checkpoint env steps, mean max_x on 2-1, completion rate, and the random-policy
  reference. Still due Thu ~15:30?
- **Q12. Row granularity** [Fig. 1b]. Is it one row per (condition, seed, checkpoint), or already averaged
  over seeds? Per-seed rows are better, because the script computes the mean and the min–max band itself.

**Selim**
- **Q13. LN-placement data** [Fig. 3b]. Are the runs on `selim/ln-placement` final (`ln_dense` and
  `ln_conv`, 3 seeds each)? Preview S: dense 1.11 / 0.95 / 1.18, conv 0.90 / 0.86 / 0.83.
- **Q14. Variation-2 verdict** [Table 3 row 7]. What is the verdict (gap fraction f, thresholds 0.75 /
  0.25)? Row 7 is phrased as "the theory needs LN only before the last layer (§3.2, Thm. 2)", because the
  paper never claims that LN on only the final layer is enough. Does this match your §7.2?

---

## ans-03: claims table draft (PR #3)

| file | what it is / what changed | how to verify |
|---|---|---|
| `report/tables/claims.tex` (changed) | The placeholder was replaced by 8 rows: claim (paper §), ours (evidence), why it differs. Every row has a LaTeX comment with its repo source. Rows 6–7 are "pending" until `criteria.csv`. | `cd report && latexmk` builds with 0 errors; Table 3 on page 6, about 0.55 page. Check each number against the comment above its row. |
| `docs/walkthroughs/ans-03.md` | Where each number comes from, and which explanations are facts vs. hypotheses | read |
| `docs/status/ans-03.md` | Status report | read |

**Changed from the group's draft list in `ans.md`**, after reading the paper (arXiv v6):
- Row 3: the paper's divergence figure (Fig. 5a) is Baird's counterexample, built to diverge. It is not
  Atari.
- Row 5: reward clipping is in the authors' config, not in the paper text.
- Row 7: the paper does not claim "final-layer LN only is enough". Its theory (§3.2, Thm. 2) only places
  LN before the last linear layer.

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

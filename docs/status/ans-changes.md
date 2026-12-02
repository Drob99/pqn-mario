# Ans: change log for Omar to verify

One entry per step, newest first. Each entry lists every file added or changed, what changed in it, and
what to check. Every file is new unless it is marked "changed". **No file outside Ans's list in the task
file has been touched:** nothing in `starter/`, `src/`, `report/*.tex`, `docs/conditions.md`, `PROJECT_LOG.md`
or `CLAUDE.md`. `git diff --stat 0caf77d -- starter/` is empty after every step.

Branches and PRs (stacked; merge in this order):
- `ans/figures` → PR #1 "ans: update-count test": ans-01, ans-02b. **Merged** (d42e9f7).
- `ans/figure-pipeline` → PR #2 "ans: figure pipeline": ans-02, this file, ans-02c (review changes).
- `ans/claims` → PR #3 "ans: claims table draft" (base `ans/figure-pipeline`): ans-03, and the merge of
  `main` at step10b (ans-03b).

---

## Open questions for Omar (please answer here or on WhatsApp)

I do not guess on these. Each one blocks or changes a specific line, named in brackets.

- **Q1. Exports** [Fig. 1a, Fig. 3, Table 3 rows 1–2]. **Answered by step10b** for `cand5m_ddqn`,
  `var_lambda` (incl. lam0) and `var_epochs`; only `var_lnplace` (variation 2) is still missing on `main`. Can you run `scripts/export_data.py` for
  `cand5m_ddqn`, `var_lambda/lam0` and `var_epochs/{e2,e4}`? `var_epochs` and `var_lambda` must be added to
  `EXPERIMENTS`; Abdou's branch adds `var_lambda`. Please also merge `abdou/lambda-sweep` and
  `selim/ln-placement`. Until then those panels show "data pending".
- **Q2. DDQN speed for the speed claim** [Table 3 row 1]. *Update:* `runs/cand5m_ddqn/*/summary.json` is now on
  `main`: 130.6 / 124.4 / 125.5 env steps/s (hosts gpu214-10, gpu213-14, gpu507-07). Against PQN at 5M
  (864–1,030) that is 6.6–8.3×. I propose to quote this one matched 5M number in row 1; please confirm. Which DDQN speed is the reference? The options are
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
- **Q6. Figure style** [all figures]. **Answered (Omar, PR #2 review):** `report/palette.md` is the single
  source of truth; figures4papers is style advice only, with no code copied. Done in ans-02c. I follow NeurIPS/ICLR figure conventions (sans font, blue/red/grey
  palette), not the Sage/serif spec in my task file. OK? Should `report/palette.md` change to match, or
  stay as it is for the LaTeX colors?

## Open questions for Abdou, Muhammet and Selim (shared in the group chat, 2026-12-02)

**Abdou**
- **Q7. `results/analysis/criteria.csv`** [check table, Table 3 rows 6–7]. What are its columns, and is it
  still due Thu ~16:30?
- **Q8. λ = 0** [Fig. 3a]. **Answered by step10b** (official lam0 exported; Fig. 3a now starts at λ = 0). `lambda_sweep_scores.csv` has no S values for `pqn_lambda0`. Will λ = 0 be exported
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

## ans-02c: review changes for PRs #2 and #3 (commit 02b99ac on `ans/figure-pipeline`, merged into `ans/claims`)

Both changes Omar asked for in the PR #2/#3 review:

| file | what changed | how to verify |
|---|---|---|
| `scripts/palette.py` (changed) | `PALETTE` now holds exactly the 9 `Name #RRGGBB` lines of `report/palette.md`, with the same names (Ink, Slate, Sage, DustyRose, WarmGrey, Ochre, Plum, Teal, Sand). A new `LINESTYLE` holds its line styles (method solid, ablation dashed, baseline dotted, variations dash-dot). `STYLE` uses only these. The figures4papers colors are gone. | `python tests/test_figures.py` → `passed test_palette_matches_report` |
| `scripts/make_figures.py` (changed) | Uses the palette.md names (`Ink`, `WarmGrey`, `Ochre`; the λ = 0.65 ring uses the `pqn` color). The docstrings no longer mention figures4papers. No logic changed. | the same test, and the synthetic run |
| `tests/test_figures.py` (changed) | New `test_palette_matches_report`: reads `report/palette.md` and checks names and hexes, line styles, and that each condition in a color's "use" column has that color and its role's line style. | Negative checks run locally: changing Sage to `#7FA38B`, or giving `pqn_lambda090` a dashed line, makes it fail. |
| `docs/walkthroughs/ans-02.md` (changed) | The style section is rewritten: palette.md is the source of truth, the layout follows general publication-figure advice (no code copied), and figures are generated once after the final export. | read |
| `results/figures/*.png` (deleted) | All three PNG previews were removed from git. `make_figures.py` still writes them when it runs (step 12). | `git ls-files results/figures` is empty |

**Not changed:** `report/palette.md`; the draft `report/figures/*.pdf` stay, as agreed. These drafts were
drawn with the old colors and get regenerated in step 12. Tests: `FIGURE_TESTS_OK`,
`UPDATE_COUNT_TESTS_OK`. `git diff --stat 0caf77d -- starter/` is empty.

**One change worth knowing:** palette.md gives each variation a single color and the dash-dot line, so
`pqn_ln_conv` moved from dashed to dash-dot. It is now told apart from `pqn_ln_dense` by its marker
(diamond vs plus) and, in Fig. 3b, by the hatched bar.

---

## ans-03b: sync with `main` after step10b (merge commit on `ans/claims`)

`main` (12cdb61, step10b) was merged into `ans/claims` with a normal merge: no conflicts, no force-push.
Then the figures were rebuilt from the official Ibex exports on `main`.

| file | what changed | how to verify |
|---|---|---|
| `report/figures/fig1_results.pdf`, `results/figures/fig1_results.png` (changed) | Fig. 1a now has DDQN (`cand5m_ddqn`, 3 seeds). Fig. 1b is still "data pending". | `PYTHONPATH="starter:." python scripts/make_figures.py` |
| `report/figures/fig3_variations.pdf`, `results/figures/fig3_variations.png` (changed) | Fig. 3a: λ = 0, 0.35, 0.5, 0.65, 0.9, 1 from the **official** runs. Fig. 3c: E = 2, 4, 8. Fig. 3b: none / all only (LN placement not on `main`). | same command |
| `report/figures/fig2_ablation.pdf` (changed) | Bytes only (PDF timestamp); the data did not change. | same command |
| `docs/status/ans-changes.md` (changed) | This entry; Q1, Q2, Q8 updated. | read |

**No code changed.** `python tests/test_figures.py` → `FIGURE_TESTS_OK`; `python tests/test_update_count.py` →
`UPDATE_COUNT_TESTS_OK`. The check table still matches step 08a for pqn / pqn_noln (all `yes`).

Final S per seed (0 / 1 / 2) from the official exports, for checking against Abdou's `criteria.csv`:

| condition | S |
|---|---|
| ddqn | 0.7756 / 0.8014 / 0.8367 |
| pqn_lambda0 | 0.8755 / 0.8926 / 0.8347 |
| pqn_lambda035 | 0.9090 / 0.9241 / 0.9402 |
| pqn_lambda050 | 1.0674 / 1.1947 / 1.2861 |
| pqn (λ = 0.65, E = 8) | 1.2404 / 1.2826 / 1.2706 |
| pqn_lambda090 | 1.2055 / 1.1535 / 1.1825 |
| pqn_lambda100 | 0.3683 / 0.6484 / 0.5334 |
| pqn_epochs2 | 1.2563 / 1.3147 / 1.3155 |
| pqn_epochs4 | 1.2270 / 1.0965 / 1.2409 |

**Notes:**
- The ans-02 remark that the λ values "equal Abdou's `lambda_sweep_scores.csv`" was about Abdou's
  **replication** runs (KW61144). The figures now use only the official runs on `main`.
- **Replications:** I have none. The branch data I used for the ans-02 preview stayed in a local scratch
  folder and was never committed, so nothing needs to move to `results/replication/`.
- Table 3 is unchanged; rows 1, 6 and 7 wait on Q2, Q3 and `criteria.csv`.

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

# Ans: change log for Omar to verify

One entry per step, newest first. Each entry lists every file added or changed, what changed in it, and
what to check. Every file is new unless it is marked "changed". **No file outside Ans's list in the task
file has been touched:** nothing in `starter/`, `src/`, `report/*.tex`, `docs/conditions.md`, `PROJECT_LOG.md`
or `CLAUDE.md`. `git diff --stat 0caf77d -- starter/` is empty after every step.

Branches and PRs (stacked; merge in this order):
- `ans/figures` → PR #1 "ans: update-count test": ans-01, ans-02b. **Merged** (d42e9f7).
- `ans/figure-pipeline` → PR #2 "ans: figure pipeline": ans-02, this file, ans-02c. **Merged** (10ad43c).
- `ans/claims` → PR #3 "ans: claims table draft" (base now `main`): ans-03, ans-03b, ans-03c, ans-03d (undone in ans-03e), ans-03e. **Merged** (3e6691b).
- `ans/claims-answers` → PR #8: ans-03f (Omar's N1–N5).
- `ans/final-figures` → PR #9 (on top of #8): ans-04a, ans-04b, later ans-04.

---

## Open questions for Omar (please answer here or on WhatsApp)

I do not guess on these. Each one blocks or changes a specific line, named in brackets.

**Answered 2026-12-02 evening (Omar, N1–N5).** Done in ans-03f except where noted.
- N1: both speeds from each run's `summary.json`, via `results/run_hardware.csv` (Thursday export; columns condition,
  seed, host, gpu, env_steps, wall_s, env_steps_per_s). Row 1 comment updated.
- N2: headline = ratio of the seed means; in parentheses the extreme ratios (slowest PQN / fastest DDQN to fastest
  PQN / slowest DDQN); no per-seed ratios (seeds not paired). Row 1 comment updated; number on Thursday (ans-04).
- N3: agreed; row 2 uses only the 5M result. The §3 text (1M smoke used the paper's faster ε; at 5M E = 2 is not
  worse than E = 8) is not in my files. Verdict from `criteria.csv`.
- N4: Omar added the style himself (PR #7: WarmGrey, dashed, marker `x`).
- N5: row 3 switches to `diagnostics.csv` `q_abs_max` on Thursday (comment added). Row 8 dropped; at most one
  sentence in §9, no numbers (not in my files).

- **N6. `ddqn_g099` in Fig. 1a.** **Answered (Omar):** yes, next to `ddqn` (γ = 0.99 confound check for §4); Omar draws it himself, so ans-04a does not touch `fig1`.
- **N5. Rows 3 and 8 data** [rows 3, 8]. Row 3's max|Q| (1,361–1,465) comes from `runs/`, and row 8 from the
  step 03b smoke runs (PROJECT_LOG). Under the official-export rule: row 3 switches to `diagnostics.csv`
  `q_abs_max` on Thursday. Row 8 has no official source (it is about our cost model). Keep it citing step 03b,
  or drop it?

**Answered 2026-12-02 (Omar, Q1–Q14).** Rule: every figure, table and verdict uses only the official export on
`main` (`results/data`, `results/analysis`, `results/heldout`); replications only as an agreement check; no
verdict before `criteria.csv` from Thursday's export.
- Q1: `var_lnplace` (and `ddqn_g099` if 3 seeds finish) in the final export Thu ~10–11; Omar owns `export_data.py`.
- Q2: speed reference = `cand5m_ddqn` at 5M; GPU per run in `results/run_hardware.csv` (Thursday).
- Q3: one number: ratio of seed-mean speeds, PQN E = 8 5M vs `cand5m_ddqn`, min–max in parentheses; paper's
  "up to 50×" (abstract) is credited to GPU-vectorized envs (§2.3). Done in row 1 (number pending, N1/N2).
- Q4: row 2 = 5M result (Fig. 1a); smoke run to §3. Done (see N3).
- Q5: Table 5 "Atari Hyperparameters", Appendix E, p. 41, arXiv:2407.04811v6. Done (row 4 comment).
- Q6: `report/palette.md` as is; figures4papers as advice only. Done in ans-02c.
- Q7: `criteria.csv`, one row per comparison: comparison, arm, reference, n_seeds, S_arm_{mean,min,max},
  S_ref_{mean,min,max}, mean_diff, pairs_ordered, criterion_a, criterion_b, gap_fraction_f, verdict,
  prereg_section. Thu 12:00. Used in ans-04.
- Q8: Fig. 3a from the official export, starts at λ = 0; never from `lambda_sweep_scores.csv`.
- Q9: Abdou's verdicts not final; only `criteria.csv`. My S values match Abdou's to 4 decimals (cross-check).
- Q10: `diagnostics.csv`, long format: condition, seed, source (train_log | final_ckpt), metric, layer, value;
  metrics q_abs_max, grad_norm_median_last500k, td_loss_median_last500k, nonfinite_updates, act_norm_mean.
- Q11/Q12: `results/heldout/summary.csv`, one row per (condition, seed, checkpoint): condition, seed, checkpoint,
  checkpoint_env_steps, n_episodes, max_x_{mean,min,max}, completion_rate; random policy = condition "random".
  Thu 15:30. Fig. 1b reads it in ans-04.
- Q13: Fig. 3b from the official `var_lnplace` runs; Selim's KW61145 runs are a replication only.
- Q14: verdict from the pre-registered f thresholds after Thursday; row 7 rewritten in Omar's wording. Done.

## ans-04b: `ddqn_g099` in Fig. 1a next to `ddqn` (branch `ans/final-figures`, PR #9)

Omar: draw `ddqn_g099` (his Ibex run, data in Thursday's 10:00 export) next to `ddqn` as the γ confound check for
§4, WarmGrey, dashed, marker `x`, label "DDQN, γ = 0.99"; skip it cleanly until the data exists.

| file | change |
|---|---|
| `scripts/make_figures.py` (changed) | `FIG1A = ('pqn', 'ddqn', 'ddqn_g099')`, used by `fig1` panel (a). The skip warning now says `skipped (data pending)`. A missing condition was already skipped (`load_condition` returns None, `curves_S` draws only present ones). |
| `tests/test_figures.py` (changed) | New `test_fig1a_ddqn_g099`: with no `ddqn_g099` CSVs, the log has "ddqn_g099 skipped (data pending)" and the panel has only the `pqn` and `ddqn` lines; with synthetic CSVs, its line is WarmGrey, `--`, `x` (3 lines). |

Checks: FIGURE_TESTS_OK (incl. `passed test_fig1a_ddqn_g099`); negative check: `FIG1A` without `ddqn_g099` makes it
fail. Visual check: `fig1` on synthetic pqn / ddqn / ddqn_g099 data, written to the scratchpad only, shows the
grey dashed `x` line under the dotted `ddqn` line and the legend "DDQN, γ = 0.99". Also UPDATE_COUNT, ACTIVATION_NORMS,
DDQN_GAMMA, LN_PLACEMENT OK; test_pqn / test_vec_env / test_eval_heldout not runnable on Windows (unchanged).
`starter/` diff empty. No figure file written to the repo (figures are made once, after the export).

After merging `main` (4230158, step11i) into this branch (9ea86f9): same results, and main's new
`tests/test_analyze_conditions.py` fails on Windows only: `UnicodeEncodeError: 'charmap' codec can't encode
character 'λ'`, from `scripts/analyze_conditions.py:151` `path.open('w', newline='')`, which uses the platform
encoding (cp1252 here, UTF-8 on Ibex). Not my file, so not changed. **N7 (Omar):** add `encoding='utf-8'` there?
Without it, `criteria.csv` written on a Windows machine would fail or differ.

Not done: Fig. 1b is still the "data pending" placeholder, because `results/heldout/summary.csv` does not exist yet.
When I build 1b from it (ans-04, after Thu 15:30), `ddqn_g099` is drawn there too if its rows are in the file.

---

## ans-04a: restore the `supplementary` palette role for `ddqn_g099` (branch `ans/final-figures`)

Omar asked for ans-03d's `supplementary` role instead of the "ablation line style" wording from PR #7: WarmGrey,
dashed, and marker `x`, so `make_figures.py` needs no open-marker code. Branched from `ans/claims-answers`
(PR #8, which contains `main` 40e5c2f), so both PRs' entries in this file do not conflict.

| file | change |
|---|---|
| `report/palette.md` (changed) | `WarmGrey #8C8C8C supplementary baseline, γ = 0.99 (ddqn_g099)`; new line style `supplementary dashed`; the note under Line styles says `ddqn_g099` has its own role. No new color name, so `report/palette.tex` is unchanged. |
| `scripts/palette.py` (changed) | `LINESTYLE['supplementary'] = '--'`; `STYLE['ddqn_g099']` uses it (still WarmGrey, `x`). |
| `tests/test_figures.py` (changed) | role regex includes `supplementary`, so the line is checked and not skipped. |

Checks (`PYTHONPATH="starter;."`, Windows): FIGURE_TESTS_OK ("10 colors and 5 line styles match"),
UPDATE_COUNT_TESTS_OK, ACTIVATION_NORMS_TESTS_OK, DDQN_GAMMA_TESTS_OK, LN_PLACEMENT_TESTS_OK. Negative check:
`supplementary dotted` in palette.md makes `test_figures.py` fail with AssertionError. Not runnable here:
`scripts/test_pqn.py`, `scripts/test_vec_env.py` (forkserver is Linux-only), `tests/test_eval_heldout.py` (Ibex
checkpoint); none of their files changed. `git diff --stat 0caf77d -- starter/` empty.

---

## ans-03f: claims table with Omar's answers N1–N5 (branch `ans/claims-answers`, new PR)

| file | change |
|---|---|
| `report/tables/claims.tex` (changed) | Row 1 comment: speed source `results/run_hardware.csv` for both sides, headline = ratio of seed means, extreme ratios in parentheses (N1, N2). Row 2 comment: N3 (§3 carries the smoke/E = 2 point). Row 3 comment: switches to `diagnostics.csv` `q_abs_max` on Thursday (N5). Row 8 removed (N5). Header: 7 rows. |
| `docs/status/ans-changes.md` (changed) | N1–N5 marked answered; this entry. |

Checks: only comment lines changed, plus the 3 removed lines of row 8 (`git diff`). The table compiles on its own
(pdflatex with booktabs/array, 1 page, no errors). `git diff --stat 0caf77d -- starter/` empty. No code changed,
so no test is affected.

---

## ans-03e: take Omar's `ddqn_g099` style from `main` (PR #7, step11h); ans-03d undone

Omar merged his own `ddqn_g099` style (PR #7, e43448d) while I pushed ans-03d (c717fbc), which followed the
11g PR comment (new `supplementary` role, open `^` marker). `main` is the decision, so in the merge of `main`
I took `main`'s `report/palette.md`, `scripts/palette.py`, `scripts/make_figures.py` and
`tests/test_figures.py` unchanged (`git checkout origin/main -- <these 4>`). After this merge `ans/claims`
differs from `main` only in the 7 ans-03 files (and this log); ans-03d's code is no longer in the PR.
Check: FIGURE_TESTS_OK on the merge result. `git diff --stat 0caf77d -- starter/` empty.

---

## ans-03d: `ddqn_g099` figure style (Omar's answer to N4, PR #3 review 11g; on `ans/claims`) — **superseded by ans-03e**

| file | change |
|---|---|
| (merge 250bb45) | `git merge origin/main` (d8f3f2f, step11g). No conflict. |
| `report/palette.md` (changed; allowed by Omar for this entry only) | New line `WarmGrey #8C8C8C supplementary baseline, γ = 0.99 (ddqn_g099)` and line style `supplementary dashed`. No new color name, so `report/palette.tex` needs no change. |
| `scripts/palette.py` (changed) | `LINESTYLE['supplementary'] = '--'`; `STYLE['ddqn_g099']` = WarmGrey, dashed, `^` (the `ddqn` marker); `OPEN_MARKER = {'ddqn_g099'}`. |
| `scripts/make_figures.py` (changed) | `PATHS['ddqn_g099'] = 'ddqn_g099'` (`results/data/ddqn_g099`, skipped with the existing warning until Thursday); `plot_band` draws `mfc='none'` for conditions in `OPEN_MARKER`. |
| `tests/test_figures.py` (changed) | Role regex includes `supplementary`, so the new line is checked, not skipped; one line checks `OPEN_MARKER == {'ddqn_g099'}` and that it uses the `ddqn` marker shape. |

Checks (Windows laptop, `PYTHONPATH="starter;."`): FIGURE_TESTS_OK ("10 colors and 5 line styles match", "13
condition ids"), UPDATE_COUNT_TESTS_OK, ACTIVATION_NORMS_TESTS_OK, DDQN_GAMMA_TESTS_OK, LN_PLACEMENT_TESTS_OK.
Not runnable here: `scripts/test_pqn.py`, `scripts/test_vec_env.py` (`ValueError: cannot find context for
'forkserver'`, a Linux-only start method) and `tests/test_eval_heldout.py` (needs Omar's Ibex checkpoint); none of
their files or imports changed. Rendering check: `plot_band` gives `ddqn` `#8C8C8C : ^ face=#8C8C8C` and
`ddqn_g099` `#8C8C8C -- ^ face=none`. `git diff --stat 0caf77d -- starter/` empty.

---

## ans-03c: merge `main` (step11f) and apply Omar's answers Q1–Q14 (on `ans/claims`)

| file | change |
|---|---|
| (merge 621c90f) | `git merge origin/main` (690247f), as asked in the PR #3 comment. No conflict. `git diff --name-status origin/main HEAD` = the 7 Ans files only. |
| `report/tables/claims.tex` (changed) | Row 1: one number (Q3), basis `cand5m_ddqn` at 5M (Q2), *pending* until Thursday's export (N1, N2); "why" cites §2.3 GPU-vectorized envs. Row 2: 5M result only, S 1.26 vs 0.80, 3/3 pairs (Q4; values from the step10b export, recheck Thursday); smoke text removed (goes to §3). Row 4: comment cites Table 5, App. E, p. 41 (Q5). Row 7: Omar's Q14 wording; Thm. 2 assumes ℓ2 and a wide net; stability vs performance; no arm diverged (to check in `diagnostics.csv`). Header: official export only. |
| `docs/status/ans-changes.md` (changed) | Q1–Q14 marked answered with their content; new questions N1–N5; branch list (PR #2 merged). |

Checks: `tests/test_update_count.py` → UPDATE_COUNT_TESTS_OK. `tests/test_figures.py` → **fails** with
`AssertionError: ({'ddqn_g099'}, {'ddqn_g099'})`, the same failure as on `main` since 10ad43c (N4); not caused by
this PR. `git diff --stat 0caf77d -- starter/` empty. Not done: no figure or code change (Q7, Q10, Q11 formats are
for ans-04, once the files exist).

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

STATUS REPORT — step12d
Goal of this step:
  Draft cleanup before the team revises; no data change (DATA FREEZE 83384c9 stays the only number source).

What I built:
  docs/checks/theorem_wording.md        Theorems 1-2 quoted from PQN.pdf (pp. 3-7) next to our Sec. 1; all assumptions
  report/sections/01_summary.tex        rewritten only where v1 overclaimed (Thm 1 content; Thm 2 ℓ2 on w and M, finite width)
  report/references.bib                 lectures "Lecture N" (10, 11, 14, 15, 16-20); @misc gallici2025code (purejaxql)
  report/refs.bib                       git rm
  report/tables/heldout.tex             mean ± std only; Note points to Fig. 1b
  report/tables/hyperparams.tex, 03_implementation.tex   code-sourced values marked and cited; reward row (clip vs 1/15)
  report/sections/04_results.tex, 05_ablation.tex       words cut; stuck-at-start sentence (item 9)
  report/main.tex, sections/07_variations.tex           \posmark page-position marks (print nothing)
  report/README.md                      citation note now names references.bib
  scripts/export_data.py, eval_heldout.py, build_diagnostics.py   ddqn_g099 in the condition lists (no other change)
  tests/test_ddqn_g099_lists.py         one test per script
  scripts/lint_report.py + tests/test_lint_report.py    the lint, plus words/pages per section and an 8-page check
  report/draft/report_draft_v2.pdf

How I verified it:
  Item 3: PQN.pdf is at docs/papers/PQN.pdf on Ibex but git-ignored (.gitignore l.29), so not in the repo; quoted
    from rendered pages 3-7. v1 overclaimed in 2 places (see the check file); fixed.
  Item 4 regeneration with the scripts as committed:
    export_data (paths redirected to the real runs/ and a scratch folder, lists as committed): 104/104 .csv.gz
      byte-identical to the freeze, incl. ddqn_g099/0,1,2.
    build_diagnostics.py run as is: git diff empty; sha256 diagnostics.csv 968fcd90..., run_hardware.csv a20dd653...
      = the freeze's.
    eval_heldout: 13 conditions, 40 tasks; the 39 (condition, seed) checkpoint sets equal the frozen per-episode files
      exactly; ddqn_g099 -> final.pt only. No 2-1 episode run.
  Tests: DDQN_G099_LISTS_TESTS_OK, LINT_REPORT_TESTS_OK (3 tests: catches, allowed cases, page arithmetic).
  Build: latexmk, 9 PDF pages; body 7.77 pages before the references (was 8.00). 0 overfull, 0 undefined.
  Lint (scripts/lint_report.py): 0 .tex problems, 0 build/PDF problems (PDF text check included).

Results / measurements:
  Words (prose only) and pages per section file — the members' caps:
    title + abstract              0.44
    01_summary          345 words 0.62     02_why_mario      155  0.25
    03_implementation   394       0.54     04_results        393  1.56
    05_ablation         272       1.13     06_claims         316  1.05
    07_variations        44       0.41     07a_lambda        207  0.34
    07b_lnplacement     348       0.55     07c_epochs        156  0.27
    08_contributions    150       0.34     09_limitations    169  0.27
    body before references        7.77 pages (limit 8)
    (pages include the floats placed in each section's span)
  Held-out episodes with max_x <= 50 (final checkpoint, of 10):
    ddqn_g099 10/10/10; pqn_lambda035 seed 1 10/10; pqn_lambda050 seed 1 10/10; pqn_ln_dense seed 1 10/10;
    every other condition and seed 0/10 (pqn, ddqn, pqn_noln, λ 0/0.9/1, E 2/4, ln_conv); random 0/10.
    All-or-nothing per checkpoint. Over all saved checkpoints: pqn 20/600, ddqn 40/600.
    -> one sentence in Sec. 4 (ddqn_g099 30/30; no final PQN or DDQN checkpoint).

Expected vs. observed:
  Regenerated outputs byte-identical to the freeze: yes, all three scripts.
  ≤ 7.8 pages by cutting Sec. 4 and 5 only: 7.77.

Surprises / risks:
  - Sec. 1 v1 misstated Theorem 1 (it is a convergence result; the two-term split comes after it).
  - eval_heldout's task indices shift with the new entry: random moves from 36 to 39, while
    slurm/eval_heldout.sbatch still has --array=0-36 (outside this step's files; the held-out run must not be
    repeated anyway).
  - build_diagnostics.py's module docstring still lists the final_ckpt conditions without ddqn_g099 (docstring left
    as is: "condition lists only").
  - Sec. 6 and Table 3 row 5 cite "(Sec. 3.2, Thm. 2)" for "only the final-layer weights affect stability"; the
    sentence is in Sec. 3.2's text, not in Theorem 2 (noted in the check file for Ans; not changed).
  - Held-out table: Training S and wall-clock now show means only (their ranges are in the Sec. 4 text).

Questions for Omar:
  None.

Suggested next step: step 13 — members revise their sections within the caps above; Friday number audit and lint.
Walkthrough: docs/walkthroughs/step12d.md

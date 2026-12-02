STATUS REPORT — step11h
Goal of this step:
  Make main green ourselves (ddqn_g099 figure style), merge PR #3 if its merge result passes everything, and fix
  the main-checkout lag (fast-forward after every push unless a task of ours is PENDING; saved as a rule).

What I built:
  PR #7 (branch omar/ddqn-g099-style, commit 953338e) -> merged e43448d:
    report/palette.md       second WarmGrey line "ablation line style, supplementary baseline ddqn with γ = 0.99
                            (ddqn_g099)" + 2 notes (first word of "use" = role; why ddqn_g099 borrows the ablation line)
    scripts/palette.py      STYLE['ddqn_g099'] = ('DDQN, γ = 0.99', WarmGrey, LINESTYLE['ablation'] '--', 'x')
    scripts/make_figures.py PATHS['ddqn_g099'] = 'ddqn_g099' (results/data/ddqn_g099); nothing else
  PR #3 (Ans) merged: 3e6691b (head 0956938)
  docs/walkthroughs/step11h.md, PROJECT_LOG.md (step11h), this report
  Memory: ff-main-checkout-after-push (the step-0 rule)

How I verified it:
  0. squeue -u $USER: 56941287_0/1/2 ddqn_g099 R, 56786990 bash R; nothing PENDING.
     git -C /ibex/user/abdaob0b/cs224-mario pull --ff-only -> 4b8541f..d8f3f2f;
     ls docs/status/step11*.md there -> step11, 11b ... 11g (step11g.md present).
  1. 'x' unused by any condition. The palette test knows only roles method/ablation/baseline/variations
     (regex in tests/test_figures.py, outside my file list). "baseline" would force dotted; a new first word
     is silently skipped; "ablation" is the only dashed role. On the branch:
       tests/test_figures.py -> "palette.md: 10 colors and 4 line styles match", "13 condition ids ...", FIGURE_TESTS_OK
       negative check (ddqn_g099 set to dotted in memory) -> AssertionError ('ddqn_g099', (..., '#8C8C8C', ':', 'x'),
       'WarmGrey', 'ablation'); so the new line is enforced
       all 8 test files OK (PQN, VEC_ENV, ACTIVATION_NORMS, DDQN_GAMMA, EVAL_HELDOUT, FIGURE, LN_PLACEMENT, UPDATE_COUNT)
     merge-tree origin/main(d8f3f2f) + branch -> c3354a0 == branch tree (main is its parent);
     gh pr merge 7 --merge --match-head-commit 953338e... -> MERGED e43448d.
  2. #3 first pass (head 04f14cc): effective diff = Ans's 7 files; merge result fceee0c (local merge == merge-tree);
     8/8 OK. gh pr merge 3 --match-head-commit 04f14cc... -> "Head branch was modified": nothing merged.
     Ans had pushed c717fbc (ans-03d: own ddqn_g099 style, "supplementary" role, open '^', test regex change) and
     0956938 (ans-03e: merge main, took main's palette.md/palette.py/make_figures.py/test_figures.py; undoes 03d).
     Second pass (head 0956938): effective diff = the same 7 files; git diff --stat origin/main origin/ans/claims --
     report/palette.md scripts/palette.py scripts/make_figures.py tests/ -> empty; merge-tree eb97867 == head tree
     == local merge; 8/8 OK. gh pr merge 3 --match-head-commit 0956938... -> MERGED 3e6691b.
  3. Main 3e6691b (tree eb97867): 8/8 test files OK. git status: only untracked .venv (symlink, worktree)
     and my docs before commit. git diff --stat 0caf77d -- starter/ -> empty.

Results / measurements:
  main green again: 8/8 test files (was 7/8 since 10ad43c).
  Merged this step: #7 (e43448d), #3 (3e6691b). Open PRs: none from the team. Abdou analysis / Muhammet
  replication: still waiting (not re-checked this step).
  Correction to 11g: there are 8 test files, not 9. 11g's "8/9" (main, #4 merge result) should read 7/8, and
  "7/8" (#3 merge result before #4) should read 6/7. Pass/fail per test was right.

Expected vs. observed (verdicts):
  Expected 8/8 on main after #7 and #3: observed 8/8.
  Not expected: Ans pushed his own fix during my test; --match-head-commit refused the stale merge as designed.

Surprises / risks:
  - The "ablation" first word is a wording workaround: palette.md now says ddqn_g099 uses the ablation line
    style, although it is not an ablation. Ans's ans-03d (now undone) had the cleaner design: a real
    "supplementary" role, checked by the test.
  - No figure draws ddqn_g099 yet (Fig. 1a plots pqn and ddqn only).
  - The harness blocks `source` and compound git commands inside a worktree, so tests there run with env.sh's
    three settings written out (REPO_ROOT, PYTHONPATH=starter:root, .venv python).

Questions for Omar:
  1. Keep the "ablation"-worded palette line, or let Ans restore ans-03d's "supplementary" role (palette.md
     role + LINESTYLE + test regex; marker stays 'x' or his open '^')?
  2. Ans's new question, verbatim (docs/status/ans-changes.md on main):
     - **N6. Is `ddqn_g099` drawn in Fig. 1a?** [Fig. 1a]. `docs/conditions.md` says "shown next to `ddqn`", but
       `fig1` still plots only `pqn` and `ddqn`; I did not add it (you said touch nothing else). Add it in ans-04?
     N1–N3 and N5 (printed in 11g) are still open; N4 is marked answered by PR #7.

Suggested next step: answer Q1, N6 and N1–N3/N5; then step 12 (export after ddqn_g099 finishes ~06:10 Dec 3).
Walkthrough:             docs/walkthroughs/step11h.md

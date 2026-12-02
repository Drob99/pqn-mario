STATUS REPORT — step11f
Goal of this step:
  Backfill the 11e status file; review and merge PR #6 (Selim replication) if clean; check official var_lnplace
  provenance; re-review PRs with new commits (#2, #3; #4 if changed) and merge the clean ones; abdou/analysis
  authors and analyze_conditions* search; all tests on main; push.

What I built:
  docs/status/step11e.md (backfill, e35f15f); merges on GitHub: #6 -> cfba5a7, #2 -> 10ad43c (after retarget to main)
  PR comment on #3 (issuecomment-7353948643); #3 retargeted to main
  PROJECT_LOG.md (step11f), docs/walkthroughs/step11f.md, this report
  Memory: status file always saved (CLAUDE.md wins over a prompt's file list)

How I verified it:
  #6: git diff --name-status main...origin/selim/replication -> 23 A, all under results/replication/selim/ or
    docs/{status,walkthroughs}/selim-rep.md; largest 618,171 B; no .pt/.npz; nothing in src/, configs, starter/,
    scripts/, results/data/, runs/.
    sha256: 20/20 identical to old paths on origin/selim/ln-placement; 18/18 run files differ from official
    runs/var_lnplace (CSV content after gunzip, summary.json). Recorded: host KW61145, cpus 64, slurm None,
    commit 1caa441, 5,000,192 steps (official: gpu208-14/18, gpu211-06/10, 5,000,192).
    S via scripts/analyse_cand5m.py facts (CPU): ln_dense 1.1119 / 0.9532 / 1.1838; ln_conv 0.8973 / 0.8647 / 0.8319
    gh pr merge 6 --merge --match-head-commit a676171558c0... -> MERGED cfba5a7 (a first attempt failed: I passed a
    malformed SHA; nothing merged then)
  git merge-base --is-ancestor 9709a48 origin/main -> yes; 9709a48 "step11: walkthrough and status; gh installed;
    PR #4 opened"
  #2/#3: palette.py vs report/palette.md: 9/9 names and hexes match, 4/4 line styles; no results/figures/*.png;
    imports numpy/matplotlib/stdlib; worktree of ans/claims head: FIGURE_TESTS_OK, UPDATE_COUNT_TESTS_OK.
    gh pr edit 2 --base main -> MERGEABLE -> merged 10ad43c. gh pr edit 3 --base main -> CONFLICTING/DIRTY;
    git merge-tree --write-tree origin/main origin/ans/claims -> exit 0; effective diff: 7 Ans files.
  #4: head still 3da98c4 (waiting). No new Abdou PR; abdou/analysis = 3 commits by Muhammet Annayev; no
    analyze_conditions* on any remote branch.
  Main 10ad43c: PQN_TESTS_OK, VEC_ENV_TESTS_OK, ACTIVATION_NORMS_TESTS_OK, DDQN_GAMMA_TESTS_OK,
    LN_PLACEMENT_TESTS_OK, UPDATE_COUNT_TESTS_OK; tests/test_figures.py -> AssertionError: ({'ddqn_g099'}, {'ddqn_g099'})
  git status: only untracked runs/var_lnplace/; git diff --stat 0caf77d -- starter/ -> empty

Results / measurements:
  Merged: #6 (cfba5a7), #2 (10ad43c).  Open: #3 (GitHub conflict from criss-cross history; owner asked to merge
  main), #4 (waiting; no new commits).
  ddqn_g099 56941287: 3 tasks running (2:33-2:44 h at 21:00).

Expected vs. observed (verdicts):
  #6 clean as expected. #3 expected mergeable after #2; GitHub disagrees with git. test_figures expected to pass
  on main; it fails (new condition ddqn_g099 has no style).

Surprises / risks:
  - main has a failing test (test_figures) since 10ad43c. My review ran tests on PR heads, not on the merge result;
    fixed in process from now on (merge-tree + worktree before merging).
  - The fix needs Ans's files (STYLE and PATHS) and a palette decision for ddqn_g099 (not in report/palette.md).
  - make_figures.py will skip ddqn_g099 until it has a PATHS entry (results/data/ddqn_g099 after export).

Questions for Omar:
  1. ddqn_g099 figure style: which palette entry and line style (e.g. WarmGrey, dashed, a distinct marker)? Then Ans
     adds it to STYLE/PATHS (and report/palette.md if a new role is needed), or you prefer to revert 10ad43c until then?

Suggested next step: decide Q1; Ans fixes test_figures and merges main into ans/claims; step 12.
Walkthrough:             docs/walkthroughs/step11f.md

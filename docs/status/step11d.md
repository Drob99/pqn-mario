STATUS REPORT — step11d
Goal of this step:
  Merge round: review every open PR against its owner's file list and the rules, run its tests on a clean worktree,
  merge the clean ones in order with merge commits, comment on the rest; then all suites on main, push.

What I built:
  Merged on GitHub (merge commits, authors kept): PR #5 -> baa8cc8, PR #1 -> d42e9f7
  Comments: PR #4, #2, #3 (exact changes requested)
  PROJECT_LOG.md (step11d table), docs/walkthroughs/step11d.md, this report. No code of mine changed.

How I verified it:
  gh pr list (open): #1 ans/figures->main, #2 ans/figure-pipeline->ans/figures, #3 ans/claims->ans/figure-pipeline,
    #4 muhammet/eval-heldout->main, #5 selim/activation-norms->main. No replication PRs, no Abdou PR.
  git diff --name-status main...<head>; git cat-file -s: no file > 5 MB, no .pt/.npz in any PR.
  Owner lists (docs/tasks/*.md): outside-list paths found = docs/status/<owner>-*.md (allowed by Omar),
    results/figures/*.png (#2, #3: not allowed).
  Tests in git worktrees (scratchpad), PYTHONPATH=<wt>/starter:<wt>, project venv:
    #4: test_noop_table_matches_preregistration, test_noop_emits_exactly_n_then_delegates, test_csv_schema,
        test_episode0_matches_direct_run_game_on_1_1 (max_x=1539, steps=133) OK; test_2_1_env_with_untrained_network
        NOT run (2-1 rule) -> 4/5
    #5: ACTIVATION_NORMS_TESTS_OK (hooked Q torch.equal to plain)
    #1-#3 (head of #3): FIGURE_TESTS_OK, UPDATE_COUNT_TESTS_OK
  #4 vs §d: episode 0 no no-ops; N_NOOPS = [0, 28, 19, 9, 22, 13, 16, 2, 11, 22]; make_env(start, one_stage=True,
    shaped=False); random reference rng 2000+i; ROW_FIELDS = schema of docs/tasks/muhammet.md; loader
    submission/agent.py.
  Ans: scripts/palette.py != report/palette.md (figures4papers hexes vs Sage/DustyRose/WarmGrey/Ochre/Plum/Teal);
    make_figures.py reads only results/data/*.csv.gz; imports numpy, matplotlib, stdlib only (no new package).
  gh pr view 5/1 -> MERGED baa8cc8 / d42e9f7; git merge --ff-only origin/main; changed paths: no src/, no configs.
  On main d42e9f7: PQN_TESTS_OK, ACTIVATION_NORMS_TESTS_OK, DDQN_GAMMA_TESTS_OK, LN_PLACEMENT_TESTS_OK,
    UPDATE_COUNT_TESTS_OK. git status: only untracked runs/var_lnplace/ (finished A runs; export in step 12).
  git diff --stat 0caf77d -- starter/ -> empty

Results / measurements:
  Merged: #5 (baa8cc8), #1 (d42e9f7).
  Left open: #4 (remove the 2-1 test; re-review next round), #2 and #3 (palette.py must equal report/palette.md;
    remove results/figures/*.png; #3 is stacked on #2).
  Jobs: Variation 2 56936209 all 6 COMPLETED 0:0 (17:33-18:03). ddqn_g099 56941287: tasks 0, 1 running, 2 pending.

Expected vs. observed (verdicts):
  Expected #4, #5 and Ans #1-#3 plus replication PRs; observed no replication or Abdou PRs open.

Surprises / risks:
  - My #2/#3 comment also asks Ans to remove the draft report/figures/*.pdf, which goes beyond Omar's wording
    (only results/figures/*.png) and those PDFs are on Ans's list. Omar may want to correct that comment.
  - The replication branches (abdou/lambda-sweep, abdou/analysis, selim/ln-placement) still hold runs at official
    paths and have no PR yet.
  - #4 will need ddqn_g099 (§k) and the agent.py placement fix (step 12) before the evaluation.

Questions for Omar:
  1. Keep or retract the extra request in the #2/#3 comment (drop draft report/figures/*.pdf)?

Suggested next step: step 12 (agent.py placement fix; final export incl. var_lnplace; re-review #4, #2, #3).
Walkthrough:             docs/walkthroughs/step11d.md

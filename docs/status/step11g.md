STATUS REPORT — step11g
Goal of this step:
  Merge round 3: PR #3 (Ans, new head 04f14cc) with Omar's ddqn_g099 style rule; PR #4 (Muhammet, new head
  27f9a68); any Abdou PR / Muhammet replication PR; replication code provenance (1caa441 vs 9709a48);
  ddqn_g099 progress; all tests on main; push. Every merge is tested on the merge result first.

What I built:
  Merge on GitHub: #4 -> 4b8541f (pinned with --match-head-commit 27f9a68)
  PR comment on #3: https://github.com/Drob99/pqn-mario/pull/3#issuecomment-7355289278 (held; style rule + how)
  docs/walkthroughs/step11g.md, PROJECT_LOG.md (step11g), this report

How I verified it:
  #3 a. new commits: 621c90f ans-rehman "Merge remote-tracking branch 'origin/main' into ans/claims" (2026-12-02
        21:22); 04f14cc ans-rehman "ans-03c: claims table and question list updated with Omar's answers Q1-Q14"
        (21:25). git diff --name-status 243ddd4 origin/ans/claims = main's step11b-11f files (via the merge) +
        M docs/status/ans-changes.md, M report/tables/claims.tex.
     b. effective diff vs main (7 files, all on Ans's owner list incl. docs/status/ans-*): A docs/status/ans-03.md,
        M docs/status/ans-changes.md, A docs/walkthroughs/ans-03.md, M report/figures/fig{1,2,3}_*.pdf,
        M report/tables/claims.tex. No results/figures/*.png; no code changed, so no new imports; nothing > 5 MB
        (only starter/pretrained.pt, already on main). palette.py == palette.md: 9/9 names+hexes, 4/4 line styles.
        ddqn_g099 is in NONE of report/palette.md, scripts/palette.py, STYLE, PATHS.
        palette.md gives "dashed" to ablation (pqn_noln, PQN family) only: no DDQN-family conflict.
     c. git merge-base --is-ancestor origin/main origin/ans/claims -> yes; GitHub MERGEABLE / CLEAN.
     d. git merge-tree --write-tree origin/main origin/ans/claims -> exit 0, tree 510a264 == head tree.
        Detached worktree at 04f14cc: PQN, VEC_ENV, ACTIVATION_NORMS, DDQN_GAMMA, LN_PLACEMENT, UPDATE_COUNT OK;
        tests/test_figures.py -> AssertionError: ({'ddqn_g099'}, {'ddqn_g099'}). Not merged; commented.
  #4 new commit: 27f9a68 Muhammet Annayev "Check only the environment spaces on held-out 2-1" (21:35);
     M tests/test_eval_heldout.py, M docs/walkthroughs/muhammet-02.md. 2-1 test body:
        env = make_env(start='2-1')
        try: assert Discrete, n == len(COURSE_MOVEMENT); Box, shape (4, 64, 84), dtype uint8
        finally: env.close()
     No env.reset()/step()/policy on 2-1 (the untrained-net test and torch import are removed).
     merge-tree exit 0, tree d2b6f5c; worktree of a scratch commit-tree of it: 8/9 OK incl. EVAL_HELDOUT_TESTS_OK
     (5/5: noop table, noop wrapper, csv schema, 2-1 spaces, episode0 == run_game on 1-1 max_x 1539);
     test_figures fails identically (pre-existing, not touched by #4). Merged; main tree == tested tree d2b6f5c.
  Abdou/Muhammet: no new PR (#1-#6 only); abdou/analysis 0efdb4a and abdou/lambda-sweep ffc526a unchanged;
     no analyze_conditions* and no results/replication/{abdou,muhammet}/ on any remote branch.
  Provenance: git diff --stat 1caa441 9709a48 -- src/ scripts/train_pqn.py -> empty; same for starter/,
     scripts/env.sh, requirements.lock.txt. train_pqn.py holds its grids (no config file). Recorded config
     (23 fields incl. placement) identical in 6/6 official vs replication summary.json pairs.
  Main 4b8541f (in place): PQN, VEC_ENV, ACTIVATION_NORMS, DDQN_GAMMA, EVAL_HELDOUT, LN_PLACEMENT, UPDATE_COUNT
     OK; test_figures FAIL (ddqn_g099). git status: only untracked runs/var_lnplace/.
     git diff --stat 0caf77d -- starter/ -> empty.

Results / measurements:
  Merged: #4 (4b8541f).  Held: #3 (test_figures; ddqn_g099 style missing).  Waiting: Abdou analysis
  (analyze_conditions.py not pushed; criteria spec not checkable), Muhammet replication runs.
  ddqn_g099 (56941287), sacct at 21:54, all RUNNING (24 h limit):
  | task | node      | elapsed | env steps  | done  | rate (last 250k) | ETA            |
  | 0    | gpu213-18 | 3:30    | 1,665,656  | 33.3% | 131.9 /s         | Dec 3 ~04:55   |
  | 1    | gpu507-03 | 3:27    | 1,548,665  | 31.0% | 125.5 /s         | Dec 3 ~05:32   |
  | 2    | gpu212-14 | 3:19    | 1,429,980  | 28.6% | 120.3 /s         | Dec 3 ~06:08   |

Expected vs. observed (verdicts):
  #3: expected the ddqn_g099 fix with the merge of main; Ans merged main but (as his N4 says) waited for the
  style decision, so the test still fails. #4: construction-only as asked; clean. Provenance: no training-path
  difference, as expected.

Surprises / risks:
  - main stays red on test_figures until #3 adds ddqn_g099 (open-marker support needs a small make_figures change).
  - test_pqn.py needs a real git checkout (calls git status); a git-archive copy fails. Merge results are tested
    in git worktrees.
  - #4's 2-1 test uses make_env defaults, not one_stage=True, shaped=False; spaces are identical, so harmless.
  - FastMarioEnv's constructor itself resets the emulator and skips the start screen (no agent actions); any
    2-1 construction does this.

Questions for Omar:
  Ans's new open questions (verbatim, docs/status/ans-changes.md on ans/claims; PR description unchanged, no new
  PR comments from Ans). N4 is answered by you in this prompt and relayed on #3:
  - N1. Speed source [row 1]. Q2 names `cand5m_ddqn` 130.6 / 124.4 / 125.5 env steps/s. These are in
    `runs/cand5m_ddqn/*/summary.json`; `results/data/cand5m_ddqn/` has only `episodes.csv.gz` (no `updates.csv`).
    Does Thursday's export put the DDQN speed under `results/` (and PQN's from `updates.csv` or `summary.json`)? I
    take both sides from the same kind of file.
  - N2. "min–max in parentheses" [row 1, Q3]. Min–max of what: the per-seed ratios (PQN seed s / DDQN seed s),
    or the extreme ratios (slowest PQN / fastest DDQN to fastest PQN / slowest DDQN)?
  - N3. Q4, E = 2 as evidence that Table-5 settings are too slow [row 2, §3]. The export does not show this.
    `var_epochs/e2` at 5M: S 1.2563 / 1.3147 / 1.3155 (mean 1.30) vs `pqn` (E = 8) 1.2404 / 1.2826 / 1.2706
    (mean 1.26); both runs have the same ε (`eps_decay_steps` 300000, `runs/*/summary.json`). So at 5M, E = 2 is
    not worse. Row 2 now uses only the 5M result and does not say 8 epochs were needed. The smoke failure was at
    1M with the paper's faster ε; §3 should say that, not that E = 2 fails.
  - N4. `ddqn_g099` style [test_figures, Fig. 1]. Same as your step11f Q1. `tests/test_figures.py` fails on
    `main` and on `ans/claims` until it has a STYLE entry. Tell me the palette.md colour, line style and marker
    (or a new palette.md role), and I add it to `scripts/palette.py` and `make_figures.PATHS`.
  - N5. Rows 3 and 8 data [rows 3, 8]. Row 3's max|Q| (1,361–1,465) comes from `runs/`, and row 8 from the
    step 03b smoke runs (PROJECT_LOG). Under the official-export rule: row 3 switches to `diagnostics.csv`
    `q_abs_max` on Thursday. Row 8 has no official source (it is about our cost model). Keep it citing step 03b,
    or drop it?
  Mine: none.

Suggested next step: answer N1-N3, N5; Ans pushes the ddqn_g099 style to #3; re-review #3 and Abdou's analysis PR.
Walkthrough:             docs/walkthroughs/step11g.md

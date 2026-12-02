STATUS REPORT — step11
Goal of this step:
  Bring Selim's LN-placement CODE (not his runs) to main with him as author, prove pqn and pqn_noln unchanged,
  launch Variation 2 (pqn_ln_dense, pqn_ln_conv x 3 seeds) on Ibex, install gh, open PR #4 (Muhammet).

What I built:
  integrate/ln-placement   cherry-picks (-x, author Salim Ksous): bc1689e->7633025 fixtures, 2077969->57257cf switch,
                           19525b4->77b6ea8 tests; 1caa441 not taken (prose only, no code/test hunk). 0 conflicts.
  main 71e661f             --no-ff merge; diff vs 12cdb61: src/pqn_net.py, src/pqn.py, scripts/train_pqn.py,
                           scripts/test_pqn.py, tests/test_ln_placement.py, tests/fixtures/pqn_net_keys_{all,none}.json,
                           docs/walkthroughs/selim-02.md (8 files, +284/-13; all on the allowed list)
  slurm/var_lnplace.sbatch copy of var_epochs.sbatch; non-comment diff = job name, --array=0-5, output, grid/experiment
  docs/conditions.md       pqn_ln_dense/conv: paths, grid tasks, job 56936209; replication note
  PROJECT_LOG.md, docs/walkthroughs/step11.md, this report
  ~/.local/bin/gh          gh 2.106.0 (outside the repo)
  PR #4                    https://github.com/Drob99/pqn-mario/pull/4 (open, not merged)

How I verified it:
  Step 0: squeue -> only 56786990 (no pending task); git status clean; HEAD = origin/main = 12cdb61
  Backward compatibility: final.pt of cand5m_pqn/ln_on/0 (pqn) and ln_off/0 (pqn_noln), load_checkpoint (strict),
    Q on 256 fixed obs (generator seed 1234), old code = git worktree at 12cdb61 (no 'placement' field), new = 77b6ea8:
    max|dQ| = 0.0 and torch.equal True for both
  --print-grid md5, old vs new: smoke 001b5c44, diag 1b60c222, mario 6a2969c7, stress a58ea23c, cand5m 170f2f24,
    var_lambda 6f2528d7, lambda_sweep 383c1da1, var_epochs 26d5f1be -> all identical
  python scripts/test_pqn.py -> PQN_TESTS_OK ("9 variation configs: one field each vs pqn_mario")
  python tests/test_ln_placement.py -> LN_PLACEMENT_TESTS_OK
  Smoke: train_pqn.py --grid var_lnplace --array-index 0 --total-env-steps 20000 -> 20,480 steps, placement dense,
    40 update rows all finite, 95 episodes, updates/episodes/summary fields identical to official runs;
    LN modules: only head.1 LayerNorm((512,), eps=1e-06). Smoke run deleted afterwards.
  Merge pushed: ls-remote main = 71e661f; sbatch commit 02851fc pushed before sbatch (HEAD = origin/main, clean)
  gh: release v2.106.0 tarball, sha256 a476449fa9625413c54a3734eded62e9e480e49f421ff08e7f3b3879c059a033,
    sha256sum -c against gh_2.106.0_checksums.txt -> OK; gh --version -> 2.106.0 (2026-11-25)
  gh auth status (token lines filtered) -> logged in as Drob99; gh pr create -> PR #4, state OPEN, 5 files
  git diff --stat 0caf77d -- starter/ -> empty

Results / measurements:
  Variation 2: job 56936209 (array 0-5), submitted 2026-12-02 16:15:42; at 16:18 all 6 PD (Priority).
    Tasks 0-2 pqn_ln_dense seeds 0-2 (§i tier 1); 3-5 pqn_ln_conv seeds 0-2 (tier 2) -> runs/var_lnplace/
    Expected 1.3-1.9 h per task once started (734-1054 steps/s measured at 8 epochs); 3 h limit; <= 18 GPU-h.
  No results looked at (none exist yet).

Expected vs. observed (verdicts):
  Expected the switch to leave pqn/pqn_noln bit-identical: observed (max|dQ| = 0.0). No verdicts in this step.

Surprises / risks:
  - submission/agent.py cannot load pqn_ln_dense/conv checkpoints (builds from use_layernorm only). Logged for
    step 12, not fixed (Omar's decision). load_checkpoint in src/pqn.py loads them correctly.
  - The first sbatch attempt did not run (a git rev-parse --short with two args failed and stopped the && chain);
    re-checked and submitted once. Only one job 56936209 exists.
  - The runs record the HEAD at their start, which can be a later docs-only commit (b014906 or this step's last).
  - Selim's, Abdou's and Muhammet's branch runs still sit at official paths on their branches; they move them.

Questions for Omar:
  None.

Suggested next step: step 12 (agent.py placement fix, final export incl. var_lnplace when 56936209 finishes).
Walkthrough:             docs/walkthroughs/step11.md

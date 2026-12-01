STATUS REPORT — step09b
Goal of this step:
  Pre-register Selim's Experiments B (λ sweep) and C (update epochs) before any of their runs; add the 6
  configs with a one-field test; dry-run the update count; size and write (not submit) the Experiment C array.

What I built:
  docs/report_plan.md (A–C version; step09b-0, b37ac4f); docs/tasks/*.md replaced (ignored); incoming/ removed
  docs/preregistration.md   + §f (B), §g (C), §h (A diagnostics), §i (priority), §j (held-out); §a–§e byte-identical
  scripts/train_pqn.py      CONFIGS (pqn_mario + pqn_lambda{0,035,050,090,100} + pqn_epochs{2,4});
                            grids lambda_sweep (12, §i order) and var_epochs (6, E=2 first)
  scripts/test_pqn.py       test_variation_configs (one field each; pqn_mario == cand5m ln_on; lam0 == 08c; grid order)
  slurm/var_epochs.sbatch   array 0-5%6, A100|V100, 12 CPUs, 64G, 3 h -> runs/var_epochs/e{2,4}/<seed>
  docs/conditions.md        + 6 rows (B: run by Abdou, his clone; C: var_epochs)
  PROJECT_LOG.md, docs/walkthroughs/step09b.md
  (edited in a git worktree and fast-forwarded, so the running var_lambda job never saw a dirty tree)

How I verified it:
  cmp of incoming files: abdou/ans/selim changed, muhammet/omar same; report_plan changed (A–C adopted)
  head -131 docs/preregistration.md == previous version (byte-identical); only additions after it
  test_variation_configs -> "7 variation configs: one field each vs pqn_mario; grids in §i order"
  python scripts/test_pqn.py -> PQN_TESTS_OK (9 tests)
  --print-grid md5 of smoke/diag/mario/stress/cand5m/var_lambda: identical before and after
  Dry run (synthetic 512-transition rollout, counter wrapped around optimizer.step):
    pqn_epochs2 +8, pqn_epochs4 +16, pqn_mario (8) +32  (= epochs x 4 minibatches)
  diff cand5m_pqn.sbatch var_epochs.sbatch -> only job name, --array %6, --output, --grid/--experiment
  git diff --stat 0caf77d -- starter/  -> empty

Results / measurements:
  Limits (sacctmgr QoS global_limits / normal; Ibex policy page): per user 24 GPUs, 1300 CPUs, 16 TB,
    1300 running jobs (2000 submitted).
  In use (18:45): bash allocation 8 CPUs; cand5m_ddqn 3 x (1 GPU, 4 CPUs) until ~22:30-23:10;
    var_lambda 2 x (1 GPU, 12 CPUs) -> 5 GPUs, 44 CPUs. Experiment C adds 6 GPUs, 72 CPUs: fits -> %6.
  Speed per 5M: E=2 1085-1402 steps/s -> 1.0-1.3 h; E=8 846-1054 -> 1.3-1.6 h (worst ever 2.29 h); E=4 in between.
  Estimated end if submitted now and started within ~15 min: E=2 ~20:15-20:35, E=4 ~20:30-20:50 (worst ~21:30).

Expected vs. observed (verdicts):
  No results; predictions logged: B — no λ beats 0.65, 0.65 beats λ=0 and λ=1; C — E=8 beats E=2, E=4 in between.

Surprises / risks:
  - var_lambda seed 1 finished (summary.json present, untracked, unread); seeds 0, 2 still running.
  - Five λ tests and two epoch tests on 3 seeds, no multiple-comparison correction (stated in §f).
  - B runs live in Abdou's clone; until access is set (09c) Omar and Muhammet cannot read them.

Submission (after Omar's approval):
  git log -1 -> cdf534f 2026-12-01 18:47:53 +0300 step09b: pre-registration B and C + configs
  git ls-remote origin main -> cdf534f (contains §f–§j; checked with git show origin/main:docs/preregistration.md)
  sbatch slurm/var_epochs.sbatch -> job 56875247 at 18:59:25; task 0 RUNNING, tasks 1-5 PENDING (Priority)
  job id recorded in docs/conditions.md and PROJECT_LOG (34befbc); var_lambda 56868178: 3/3 COMPLETED (unread)
  Step 09b commits: b37ac4f (report plan A–C), cdf534f (pre-registration B and C + configs),
                    34befbc (Experiment C submitted), and this status update.
  Go-signal: "pre-registration B/C pushed at cdf534f, Abdou may launch the λ sweep"

Questions for Omar:
  None.

Suggested next step: 09c, teammate access (option A) once you send the Ibex usernames.
Walkthrough:             docs/walkthroughs/step09b.md

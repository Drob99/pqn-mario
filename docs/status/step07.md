STATUS REPORT — step07
Goal of this step:
  (a) PQN pre-flight "pqn_mario" (Table 5 except scale 1/15, 8 epochs, eps 1.0 -> 0.05 over 300k
      absolute), LN on/off x 2 seeds, criteria pre-registered first (6b594f5).
  (b) submission/agent.py for our PQN checkpoints, and a smoke-model package for teammates.
  PQN logged as "recommended, pending group decision".

What I built:
  src/pqn.py                 PQNConfig.eps_decay_steps (absolute decay; 0 = old fraction behaviour)
  scripts/test_pqn.py        hand check of the absolute schedule
  scripts/train_pqn.py       MARIO / MARIO_GRID (--grid mario): 0/1 ln_on s0/s1, 2/3 ln_off s0/s1
  slurm/pqn_mario.sbatch     array 0-3, A100|V100, 12 CPUs, 64G, 55 min
  submission/agent.py        load_policy(path) -> .actions/.reset()/.act(obs); loads PQN and starter DDQN
  share/smoke_models/        4 models + agent.py + pqn_net.py + README.md (only README tracked)
  share/smoke_models.zip     the package
  .gitignore                 share/** except READMEs

How I verified it (cn509-07-l, CPU):
  python scripts/test_pqn.py -> PQN_TESTS_OK (eps 0/150/300/9000 -> 1.0/0.525/0.05/0.05)
  train_pqn.py --grid mario --array-index {0,3} --total-env-steps 2000 -> 2,048 steps each, configs as
    intended, logged eps 0.99351 at 2,048 (= 1 - 0.95*2048/300k)
  Q-values of submission/agent.py vs starter load_agent (DDQN) / our load_checkpoint (PQN), 64 random
    inputs -> max |dQ| = 0.0 for all four
  verify.py from a fresh copy of starter/ + agent.py + pqn_net.py, PYTHONPATH unset:
    ddqn_scratch_s1   STAGES CLEARED: 1  GAME SCORE: 18800   (starter agent.py: 1 / 18800)
    ddqn_explorego_s0 STAGES CLEARED: 2  GAME SCORE: 42250   (starter agent.py: 2 / 42250)
    pqn_explore_s1    STAGES CLEARED: 1  GAME SCORE: 18800
    pqn_reuse_s0      STAGES CLEARED: 1  GAME SCORE: 19850
  zip extracted to scratch, sha256sum -c against README -> 6/6 OK
  git diff --stat 83456df -- starter/  -> empty

Results / measurements:
  Job 56818353 (pqn_mario) submitted 2026-12-01T03:50 at e49d438; 4 tasks on V100:
    0 ln_on/0  1 ln_on/1  2 ln_off/0  3 ln_off/1 -> runs/pqn_mario/<ln_on|ln_off>/<seed>
    Task 0 at 675k env steps after 10 min (1,112 steps/s); eps = 0.05 from 300k on.
  Package: /ibex/user/abdaob0b/cs224-mario/share/smoke_models.zip, 21,159,644 bytes (20.2 MiB)

Expected vs. observed:
  Pre-flight prediction (LN-on first clear ~250-450k, last-100k share 0.4-0.6, near miss or narrow
  pass; LN on/off not visibly different): not analysed yet. The runs finish ~10 min after this report.

Surprises / risks:
  - 8 epochs ran at ~1,110 steps/s here vs 606/986 in 06a (node contention then), so the 55 min
    walltime has a large margin.
  - verify.py plays past 1-4 into the held-out 2-1 if a model clears 4 stages. The smoke models clear
    at most 2, so no game reached 2-1; a stronger model would.
  - Our agent.py replaces the starter's in the teammate's folder; it plays DDQN models identically.

Questions for Omar:
  1. Next step: analyse 56818353 against the pre-registered pre-flight criteria (same tools as 06b)?

Suggested next step: 07b, apply the pre-flight and LN criteria to runs/pqn_mario.

Walkthrough:             docs/walkthroughs/step07.md

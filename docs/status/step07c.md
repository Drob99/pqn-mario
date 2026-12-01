STATUS REPORT — step07c
Goal of this step:
  Log Omar's step07b answers. Verify that a run cut at step b equals a run of budget b. Pre-register
  the final LN ablation criterion. Then launch the 5M final-candidate runs from scratch:
  DDQN baseline x 3 seeds and pqn_mario LN on/off x 3 seeds.

What I built:
  scripts/test_pqn.py       test_budget_independence: PQN eps identical at budgets 1M/5M, lr fixed after
                            updates, starter DDQN eps floor at step 299,572 (no budget term)
  scripts/train_pqn.py      CAND5M_GRID (--grid cand5m): 0-2 LN on seeds 0-2, 3-5 LN off seeds 0-2
  slurm/cand5m_pqn.sbatch   array 0-5, A100|V100, 12 CPUs, 64G, 3 h, 5M env steps, checkpoints every 250k
  slurm/cand5m_ddqn.sbatch  array 0-2 (seed = task id), A100|V100, 4 CPUs, 32G, 16 h, scripts/ddqn_ref.py
                            unchanged (from scratch, guarded + logged env, eval off, snapshot every 250k)
  PROJECT_LOG.md            07b answers (1)-(4), budget-independence check, roles table, pre-registered
                            criterion and prediction (commit b1ee2e4, before submission), job IDs
  docs/walkthroughs/step07c.md

How I verified it (cn509-07-l, CPU):
  python scripts/test_pqn.py -> PQN_TESTS_OK
    "PQN eps identical at budgets 1M/5M; lr fixed; DDQN eps floor 0.05 from step 299,572"
    (first attempt failed on 0.05 vs 0.050000000000000044; fixed with math.isclose)
  train_pqn.py --grid cand5m --print-grid -> 6 tasks as above; --grid mario unchanged (4 tasks)
  train_pqn.py --grid cand5m --array-index {0,5} --total-env-steps 2000 -> 2,048 steps each;
    summary: (LN True, seed 0) and (LN False, seed 2), max_grad_norm 10.0, eps_decay_steps 300000,
    num_epochs 8; final.pt written; 0 guard events
  ddqn_ref.py --total-env-steps 2000 --seed 2 -> 2,000 steps; summary seed 2, eps_start 1.0,
    eps_decay 0.99999, lr 0.00025; episodes.csv + final.pt; 0 guard events
  Check runs deleted afterwards (runs/check07c_*).
  Criterion committed (b1ee2e4) before sbatch; squeue after submit: both arrays PD (Priority).
  git diff --stat 83456df -- starter/  -> empty

Results / measurements:
  Jobs:   PQN 56840622 (array 0-5) -> runs/cand5m_pqn/ln_{on,off}/{0,1,2}/
          DDQN 56840623 (array 0-2) -> runs/cand5m_ddqn/{0,1,2}/
  Labels: baseline = cand5m_ddqn; method = cand5m_pqn/ln_on; ablation = cand5m_pqn/ln_off
          (valid if the group chooses PQN and B <= 5M).
  Expected time: PQN ~1.7 h/task (834 steps/s slowest measured); DDQN ~10.9 h/task (128 steps/s).
  Requested: 6 x 3 h + 3 x 16 h = 66 GPU-h at most (approved in the prompt).
  No results yet.

Expected vs. observed (verdicts):
  Budget independence: as expected; no budget-dependent schedule in either method.
  Pre-registered ablation (last 500k mean of 100k-window 1-1 clear shares): LN-on > LN-off iff
    (a) all 3 seed pairs higher AND (b) mean difference > the larger within-condition max-min spread.
  Prediction: "LN-on not shown better than LN-off" (~55%): (a) likely, (b) fails as both near a ceiling.
  Baseline vs method (prediction only): 1-1 share within +/-0.1; PQN LN-on more stages per episode.

Surprises / risks:
  - DDQN walltime margin is only 1.47x (16 h vs 10.9 h at the slowest measured speed). A slower node
    would hit the limit, but snapshots every 250k keep everything up to the last one.
  - The criterion uses training episodes at eps 0.05, not greedy play: the shares include exploration.
  - At 5M the agents may clear 1-4 often; those episodes end at the 2-1 guard (truncated, bootstrapped).
    Guard counts will be reported; so far all 0.

Questions for Omar:
  None.

Suggested next step: when the jobs finish, analyse cand5m against the pre-registered criterion (window shares, stages/episode).
Walkthrough:             docs/walkthroughs/step07c.md

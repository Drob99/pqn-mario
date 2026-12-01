```
STATUS REPORT — step06a
Goal of this step:
  Overnight decision runs. Part A: why PQN learns less per env step than DDQN (one variable per
  variant). Part B: Explore-Go's central claim (generalisation) on a validation stage V = 3-1.
  Predictions and V fixed in PROJECT_LOG before any code (commit a2fc038).

What I built:
  scripts/train_pqn.py          DIAG_GRID (v1 reuse: 8 epochs; v2 gamma 0.9; v3 eps 1.0->0.05 over 300k), --grid
  scripts/ddqn_explore_go.py    starter train_agent unchanged; make_env -> LoggedEpisodes(CountedBudget(ExploreGo(
                                guarded env))), DDQNAgent recorded; BudgetReached at agent+phase = 1M -> save policy
  scripts/ddqn_ref.py           LoggedEpisodes logs counted steps when the env has counted() (plain DDQN unchanged)
  scripts/eval_validation.py    20 episodes, eps 0.05, one_stage, unshaped, on 3-1 and 1-1, per final checkpoint
  slurm/pqn_diag.sbatch, slurm/ddqn_family.sbatch, slurm/eval_validation.sbatch

How I verified it (cn509-07-l, CPU, 2,000 steps each):
  train_pqn.py --grid diag --array-index 0 -> 2,048 steps, num_epochs 8, gamma 0.99; smoke mapping unchanged
  ddqn_explore_go.py --budget 2000 -> stops at 2,002 counted (839 agent + 1,163 exploration), final.pt saved
  ddqn_ref.py --seed 1 --total-env-steps 2000 -> as before
  eval_validation.evaluate(test checkpoint, 2 episodes) -> works; make_env(start='3-1') starts at world 3 stage 1
  sbatch --test-only on all three -> accepted
  git diff --stat 0caf77d -- starter/  -> empty

Results / measurements:
  Index mapping:
    56801439 pqn_diag (A100|V100, 12 CPUs, 45 min) -> runs/pqn_diag/<variant>/<seed>
      0 v1_reuse/0   1 v1_reuse/1   2 v2_gamma/0   3 v2_gamma/1   4 v3_eps/0   5 v3_eps/1
    56801440 ddqn_family (A100|V100, 4 CPUs, 4 h 30 min)
      0 ddqn_explore_go/0   1 ddqn_explore_go/1   2 ddqn_ref/1 (plain DDQN seed 1)
    56801441 eval_validation (CPU, 1 h), --dependency=afterok:56792597:56801440 -> results/smoke/eval_validation.json
  Submitted 2026-12-01 00:14:57 at commit d80088e. DDQN reference 56792597 at 570,602 steps (00:11), 132 steps/s.

Expected vs. observed:
  Predictions logged (a2fc038): v1 closes most of the gap to DDQN, v2/v3 less; DDQN+Explore-Go higher on 3-1
  than DDQN by less than the seed gap. No results yet.

Surprises / risks:
  - The shaped env's stall counter runs through the exploration phase: a phase ending stalled leaves the
    agent few steps (an episode of 3 agent steps seen in the CPU check). It counts against Explore-Go.
  - The eval job waits on afterok: if any family task or 56792597 fails, it never starts (cancel it then).
  - ~250 new lines (scripts 220, sbatch 60), above ~200.
  - Still to do when 56792597 ends: python scripts/analyse_pqn_smoke.py (not run yet).

Questions for Omar:
  1. If the eval job is stuck because one training task failed, re-run the evaluation by hand on the
     checkpoints that exist (the script skips missing ones)?

Suggested next step: 06b, analyse the diag runs and the 3-1 evaluation; then choose the paper and budget.

Walkthrough:             docs/walkthroughs/step06a.md
Commit:                  the commit that adds this file. A file cannot contain its own commit's
                         hash, so look it up: git log -1 --format=%h -- docs/status/step06a.md
```

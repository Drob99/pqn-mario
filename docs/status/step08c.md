STATUS REPORT — step08c
Goal of this step:
  Finish 08b (push). Then Variation 1: pre-register lambda 0 vs 0.65 (f3a7998 rule, S last 500k),
  add the var_lambda grid (method config, lam = 0, seeds 0-2, 5M), verify on CPU, submit, push. No analysis.

What I built:
  git push -u origin --all     main pushed; ls-remote refs/heads/main = fc84ebc = local HEAD (at that time)
  scripts/train_pqn.py         VAR_LAMBDA_GRID (3 entries: MARIO + LN on + lam 0.0, seeds 0-2); --grid var_lambda
  slurm/var_lambda.sbatch      array 0-2, A100|V100, 12 CPUs, 64G, 3 h, 5M steps -> runs/var_lambda/lam0/<seed>
  PROJECT_LOG.md               08b push confirmation; 08c reason, runs, criterion, prediction, compute; job id
  docs/walkthroughs/step08c.md

How I verified it (cn509-07-l, CPU):
  git ls-remote origin -> fc84ebc refs/heads/main (== git rev-parse HEAD)
  python scripts/train_pqn.py --grid var_lambda --print-grid -> 0-2: lam 0.0, LN on, scale 1/15, 8 epochs,
    eps 0.05 over 300k, seeds 0/1/2
  python scripts/test_pqn.py -> PQN_TESTS_OK (incl. test_lambda_zero_is_one_step: lambda=0 == r + 0.99 (1-term) maxQ)
  train_pqn.py --grid var_lambda --array-index 0 --total-env-steps 2000 -> 2,048 steps, 0 guard, finite;
    config vs cand5m_pqn/ln_on/0: only lam (0.65 -> 0.0), total_steps, device, experiment differ
  criterion committed 4149a91 before sbatch; sbatch -> 56868178; squeue -> 56868178_[0-2] PD (Priority)
  git diff --stat 0caf77d -- starter/  -> empty

Results / measurements:
  Job 56868178 (var_lambda, 3 tasks, <= 3 h each, <= 9 GPU-h), pending at submission.
  The lambda 0.65 arm (cand5m_pqn/ln_on, step08a): S = 1.2404 / 1.2826 / 1.2706.

Expected vs. observed (verdicts):
  Prediction (Omar's): "lambda 0.65 > lambda 0". No result yet; analysis is Abdou's.

Surprises / risks:
  - The two arms run at different commits (aa81760 vs 4149a91); the training code is unchanged between
    them (only a grid entry, export and analysis scripts were added).
  - The lambda 0.65 arm's S is already known (08a); the criterion was fixed in the prompt, not chosen after it.
  - DDQN 56840882 still running (~5 h in, 24 h limit).

Questions for Omar:
  None.

Suggested next step: Abdou analyses var_lambda against the 08c criterion once 56868178 finishes.
Walkthrough:             docs/walkthroughs/step08c.md

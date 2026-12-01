STATUS REPORT — step07c-amend
Goal of this step:
  (1) Give the DDQN baseline array a safe walltime (24 h) if none of its tasks had started.
  (2) Amend the pre-registered ablation criterion to a primary metric without a ceiling (stages cleared
      per episode), before any cand5m result is looked at.

What I built:
  slurm/cand5m_ddqn.sbatch  --time 16:00:00 -> 24:00:00 (+ comment); nothing else changed
  PROJECT_LOG.md            old criterion marked "[SUPERSEDED BEFORE RESULTS ...]"; new step07c-amend entry:
                            timestamped no-results statement, walltime change, amended criterion, prediction
  docs/walkthroughs/step07c_amend.md
  No code (the analysis step will add the S computation).

How I verified it:
  date -Is -> 2026-12-01T11:29:49+03:00; squeue -j 56840623 -> 56840623_[0-2] PD (Priority), state set {PD}
  scancel 56840623 -> sacct: CANCELLED; sbatch slurm/cand5m_ddqn.sbatch -> 56840882
  squeue: 56840882_[0-2] PD, TIME_LIMIT 1-00:00:00; 56840622_0 R (gpu210-14), 56840622_[1-5] PD
  stages_cleared column present in the episodes.csv format (header checked on runs/pqn_mario/ln_on/0 and
    runs/ddqn_ref/0 only; no runs/cand5m_* file opened)
  Amendment committed (22e0d06) before any cand5m result was opened.
  git diff --stat 83456df -- starter/  -> empty

Results / measurements:
  Jobs now: PQN 56840622 (array 0-5, unchanged); DDQN 56840882 (array 0-2, 24 h), replacing 56840623.
  DDQN margin: 24 h / 10.9 h = 2.2x (was 1.47x).
  Max requested GPU-h: 6 x 3 + 3 x 24 = 90.

Expected vs. observed (verdicts):
  Amended PRIMARY: S = mean stages_cleared over training episodes ending in the run's last 500k env steps.
    "LN-on > LN-off" iff (a) S higher for LN-on in all 3 seed pairs AND (b) difference of condition
    means > max(max-min spread within LN-on, within LN-off). Otherwise "not shown better".
  SECONDARY (not decisive): 1-1 clear share per 100k window (and last-500k mean); guard events per run.
  Prediction: "LN-on > LN-off" on S (~55%), opposite to my 07c prediction on the capped metric, for
  the ceiling reason only.

Surprises / risks:
  - A heredoc briefly removed two backticked words from the log entry (`stages_cleared`, `episodes.csv`);
    repaired before the commit.
  - S has its own ceiling at 4 (clearing 1-4 ends at the 2-1 guard); it is far from binding at 1M.
  - S counts episodes at eps 0.05, so it measures training behaviour, not greedy play.

Questions for Omar:
  None.

Suggested next step: when both arrays finish, analyse cand5m against the amended criterion.
Walkthrough:             docs/walkthroughs/step07c_amend.md

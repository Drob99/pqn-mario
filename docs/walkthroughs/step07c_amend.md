# Step 07c-amend: a longer DDQN walltime, and a primary metric without a ceiling

## Big picture

Two fixes to step 07c, made before any 5M result was looked at. That timing is what keeps the
pre-registration honest: changing a criterion is fine, as long as it happens before the data can
influence the change.

## 1. DDQN walltime: 16 h → 24 h

- The estimate is 5M steps / 128 steps/s (the slowest DDQN we measured) = 10.9 h.
- 16 h left only 1.47× margin, and in 06a a shared node ran ~40% slower: 10.9 × 1.4 ≈ 15.3 h, right
  at the limit.
- Cancelling is only safe while nothing runs, so I checked `squeue -j 56840623` first. All three
  tasks were PD (pending), so I cancelled the array and resubmitted it with `--time=24:00:00`.
- The new job is **56840882**. The only change in `slurm/cand5m_ddqn.sbatch` is the `--time` line
  and its comment.

## 2. Amended criterion: stages cleared per episode

**Why change it.** Step 07c's primary metric was the 1-1 clear share, which cannot go above 1.
I predicted that at 5M both LN-on and LN-off would sit near a ceiling there. If so, the metric could
not show a real difference: both conditions would read ~0.9 whatever LayerNorm does.
- `stages_cleared` per episode keeps counting: 1-2, 1-3, 1-4.
- Its own ceiling is 4, because clearing 1-4 hits the 2-1 guard.
- A better agent shows up as a higher number long after 1-1 is solved.

**What is computed** (no new code yet; the analysis step will add it):
- for each run, take every training episode in `episodes.csv` that ended in the run's last 500k env
  steps, and average its `stages_cleared`; call that S;
- the decision rule is the same as before, applied to S: LN-on must beat LN-off in every seed pair,
  and the difference of the means must exceed the larger max − min spread within a condition.

**What stays.**
- The original criterion is still in PROJECT_LOG.md, marked "superseded before results".
- The 1-1 clear share and the guard-event count are reported as secondary numbers that do not decide
  anything.

**A detail of the log entry.** It states, with a timestamp, that no cand5m file had been opened. I
also checked that the `stages_cleared` column exists using *earlier* runs' CSV headers (pqn_mario,
ddqn_ref), not the new ones.

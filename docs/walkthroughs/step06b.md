# Step 06b: analysing the overnight runs, and the smoke-test summary

## Big picture

Step 06a launched three things overnight:
- six PQN runs, each changing one thing from the smoke config;
- two DDQN + Explore-Go runs plus a second plain-DDQN seed;
- an evaluation of the four DDQN-family checkpoints on the validation stage 3-1 and on 1-1.

This step turns their logs into answers. It does so in four moves:
1. **Criteria first.** The two pass/fail rules were copied into PROJECT_LOG and committed (ed76d3e)
   before any number was looked at, so the verdicts cannot be bent to fit the data.
2. **Same plots as 03b.** The diag runs are drawn on the same axes as the smoke base and both DDQN
   seeds, at equal env steps.
3. **Measured cost.** The step-02b cost model is re-run with the speeds the runs actually reached.
   Before, it used speeds modelled from micro-benchmarks.
4. **SUMMARY.md.** One page that puts the three papers side by side. It does not choose; Omar does.

## `scripts/analyse_pqn_smoke.py` (changed)

Three small changes let the 03b analysis be reused:
- **`load_runs(experiments, ddqn_seeds)`** takes a list of experiment folders and DDQN seeds.
  - The defaults, `('pqn_smoke',)` and `(0,)`, reproduce step 03b exactly.
  - The reward scale is now read from each run's `summary.json` config, not guessed from the run
    name. The diag names (`v1_reuse`, …) don't contain "rs15".
- **`plot_updates(runs, tag)` / `plot_episodes(runs, tag)`.** The tag goes into the file name, so
  `tag='_diag'` writes `pqn_diag_*.png` without overwriting the 03b figures.
- **`windowed` skips windows with fewer than `MIN_EPISODES = 5` episodes.** PQN collects 512-step
  rollouts, so a run logs a few episodes just past 1M. They formed a last 20k window of one or two
  episodes, which plotted as a spike to 1.0 clear share. That spike was in the 03b figure too.
  Averages over one episode are not a rate.

## `scripts/analyse_overnight.py` (new)

Read it top to bottom.

- **`Criteria`** holds every number the pre-registered rules use:
  - the 300k–400k window;
  - the 500k first-clear limit;
  - the one-half share fraction;
  - the 15-step stall cut-off;
  - P = 6 and H = 48 for the decision table.

  Keeping them in one dataclass makes it easy to check them against PROJECT_LOG.
- **`clear_stats(ep, c)`.** For one run's episodes.csv:
  - *first clear* = env steps logged at the end of the first episode with `stages_cleared >= 1`;
  - *share* = the fraction of episodes ending inside the window that cleared 1-1.

  An episode belongs to the window in which it ends.
- **`pqn_criterion`** applies the PQN rule to each variant, in two readings of "the DDQN reference's
  share":
  - against the higher of the two DDQN seeds, which is the stricter reading and the one in the
    verdict;
  - against seed 0 only, the original reference job.

  PROJECT_LOG fixed both readings before the analysis. Here they agree: no variant passes either.
- **`eval_criterion`** is the Explore-Go rule. It passes only if the *worst* EG seed beats the *best*
  plain-DDQN seed on 3-1. With 2 seeds that is the simplest rule that cannot be passed by one lucky
  seed.
- **`early_stall_share`** measures the 06a artifact: episodes ended by the stall kill within 15 agent
  steps.
  - `length` in episodes.csv counts agent steps only. Explore-Go's phase runs inside `reset()`, before
    `EpisodeLog.record` is ever called.
  - Plain DDQN is computed the same way as a reference.
- **`measured_speeds` / `measured_cost`** gather `steps_per_s` from every `summary.json` and feed the
  **slowest** run of each kind into `cost_model.largest_budget` and `makespan_h`, unchanged from
  step 02b.
  - Why the slowest: the makespan model says a batch of jobs lasts as long as its slowest run, and
    which node a job lands on is luck.
  - DRND has no training run, so its modelled speed is scaled by PQN's measured/modelled ratio. Both
    are dominated by the 16-env emulator. The output labels this as an estimate.
- **`plot_eval`** draws every evaluation episode as a dot and the mean as a bar. With 20 episodes per
  checkpoint and a very skewed distribution (most die at the same spot, a few go far), the dots show
  more than a mean ± std would.
- **`main`** keeps the smoke base (`ln_on_rs15`), the three variants and both DDQN seeds, then
  writes:
  - `overnight.json` (everything);
  - `overnight.md` (tables);
  - the figures.

  It reuses `summary_rows` from 03b, so the diag table has the same columns, greedy checks included.

## `results/smoke/SUMMARY.md` (hand-written from the generated files)

- One section per paper: what was measured and what it means.
- Then the cost table recomputed from measured speeds.
- Then the decision table Omar asked for.

Every number in it comes from `overnight.md`/`.json`, `eval_validation.json`, or the step-04/05
result pages.

## What to take away

- **PQN.** Its slow start is mostly a schedule problem.
  - ε falls to 0.001 by 100k, before the agent ever clears 1-1.
  - A slower ε decay (v3) or more reuse (v1) each make it clear 1-1 by the end, but neither gets near
    DDQN by 400k.
- **Explore-Go.** No sign of better generalisation at 1M steps; the direction is even the other way.
  The noise between episodes is as large as the differences.
- **Cost.** Measured speeds are slower than modelled for every method:
  - DDQN 128 vs 156;
  - PQN 1,085 (slowest) vs 1,792;
  - Explore-Go 128 vs 188 counted.

  The affordable budget drops accordingly.

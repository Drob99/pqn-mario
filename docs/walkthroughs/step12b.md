# Step 12b walkthrough: the submission package, #9, a held-out label fix and two data tables

Everything in this step works without ddqn_g099, which is still training. Nothing touches 2-1 except reading
the per-episode file that step 12a already wrote, and no episode is re-run.

## 1. A self-contained submission folder

The grader copies our `agent.py` next to `verify.py`, and `agent.py` imports `pqn_net`. In 12a,
`submission/` held only `agent.py` and `final.pt`. `verify.py` worked there only because a copy of
`src/pqn_net.py` had been put next to it by hand.

Now `submission/pqn_net.py` is that copy, committed. A copy can drift from its original, so
`tests/test_submission_package.py` compares the two files **byte for byte**. Its second test makes sure
the comparison really fails on a one-byte change. I also checked that by appending a line to the copy
and watching the test fail.

The interface check was redone in a clean folder holding only the starter files and the contents of
`submission/`, with `PYTHONPATH` unset. The script prints where each module was imported from: all four
(`agent`, `pqn_net`, `ddqn`, `mario_env`) came from that folder. So nothing was borrowed from the repo,
and no other file is needed. `verify.py` itself ran once in 12a and was not run again.

## 2. Merging Ans's figures (#9) without pushing to main

GitHub refused #9 because of a "criss-cross" history: after #8 was merged, main and Ans's branch had two
merge bases. git resolves that cleanly, but GitHub's check does not. The fix keeps every rule:
- a new branch from main;
- a real merge commit of Ans's branch (his 4 commits and authorship unchanged);
- all tests on that merge result;
- a normal PR (#16), merged with `--match-head-commit`, so GitHub merges exactly the tested commit.

(It needs the full 40-character hash; the short form is rejected.)

Once main contained Ans's head commit, GitHub marked #9 itself as merged, so there was nothing to close.

## 3. The 5,000,192 label

`scripts/eval_heldout.py` names every `final.pt` "5,000,000 env steps". A PQN run stops after the rollout
that crosses 5M, at 5,000,192, and its `summary.json` records that. The fix is in the summary step only.
For a `final.pt`, `summarize_heldout.py` reads `total_env_steps` from the run folder's `summary.json`,
two levels above the checkpoint, and stops with an error if it is missing. `step_N.pt` keeps the N
from its name.

The per-episode file `heldout_2-1.csv` was left as it is: its sha256 is unchanged, and it still says
5,000,000 for the finals. Only `summary.csv` was regenerated from it: 30 rows changed, and only in that
column.

## 4. `results/run_hardware.csv` and the speed ratio

Each official run's `summary.json` gives the host, env steps, wall-clock and speed. It doesn't record
the GPU, so `scripts/build_diagnostics.py` asks `sacct` for the job's allocated resources
(`gres/gpu:v100=1` → `v100`). All 36 runs used V100s.

Table 3 row 1 compares mean speeds over seeds: PQN 963.4 vs DDQN 126.8 env steps/s, a ratio of 7.60
(6.62–8.28 at the extremes). The GPUs match, but the CPUs don't: each PQN task had 12 CPUs for 16
emulators, and DDQN had 4 for 1. So this is the speed of each method as we ran it, not on identical
machines.

## 5. Diagnostics

`results/analysis/diagnostics.csv` is in long format, one value per row, so new conditions or metrics
add rows, not columns:

| column | meaning |
|---|---|
| `condition`, `seed` | the run |
| `source` | `train_log` (`updates.csv`) or `final_ckpt` (`final.pt`) |
| `metric`, `layer` | what was measured (`layer` only for activation norms) |
| `value` | the number |

**Training-log metrics** (every PQN condition; DDQN logs no updates):
- `q_abs_max`: the largest |Q| logged during the whole run, in raw reward units;
- `grad_norm_median_last500k`: the median gradient norm (before clipping) over the last 500k env steps;
- `td_loss_median_last500k`: the median TD loss over the same window, converted to raw units by
  dividing by reward_scale², because the logged loss is in scaled units squared;
- `nonfinite_updates`: update rows with a NaN or inf anywhere. It is 0 for all 33 runs.

**Checkpoint metrics** (pqn, pqn_noln, ln_dense, ln_conv, ddqn) on one fixed batch:
- `act_norm_mean`: for each layer (conv1, conv2, conv3, dense), the size of that layer's output
  *before* any LayerNorm, averaged over the batch. This uses Selim's `measure_network` unchanged, which
  also works for the DDQN network because it has the same layers.
- `q_abs_max`: the largest |Q| on the batch, in raw units. PQN networks predict Q in reward × 1/15
  units, so they are divided by their saved `reward_scale`; DDQN needs no conversion.

**How the batch is built** (`build_batch`): a uniformly random policy, with actions drawn by
`np.random.default_rng(0)`.
- 128 frames on 1-1 and 128 on 1-2, the two levels the agents meet in training.
- `one_stage=True`, so an episode ends at the flag or a death and never moves on.
- Every 8th frame is kept, so neighbouring frames are not near-copies.
- The stored previous action is the one that produced the frame, as in training.
- An assert stops the build if a frame is ever outside its level, so 2-1 is impossible.
- The batch has the same sha256 every time (tested).

A random policy is used so that no condition's own behaviour shapes the batch they are all measured on.

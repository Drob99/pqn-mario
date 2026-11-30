# Step 03a-3 walkthrough: the smoke runs, and how to read |Q|

## Big picture

03a-1/2 built PQN and tested it on CPU. This step makes the runs submittable and submits them:
- **6 PQN runs** (job array 56790763), 1M env steps each:
  - LayerNorm on/off × seeds {0, 1} at reward_scale 1/15;
  - LayerNorm on/off at scale 1.0, seed 0.
- **1 DDQN reference** (job 56790764): the unchanged starter trainer from scratch, 1M steps, logged
  in the same `episodes.csv` format.

Step 03b analyses them: does |Q| stay bounded with and without LayerNorm, and how far does Mario
get (max_x)?

## How to read max|Q|: the bound r_max / (1 − γ)

Q(s, a) is an expected discounted return, E[r_t + γ r_{t+1} + γ² r_{t+2} + …]. If no single step's
reward can exceed r_max, then no return can exceed

  r_max + γ r_max + γ² r_max + … = r_max (1 + γ + γ² + …) = r_max / (1 − γ).

The last step is the geometric series: for 0 ≤ γ < 1, S = 1 + γ + γ² + … satisfies S = 1 + γS,
so S = 1 / (1 − γ).

- Our numbers: the largest per-step reward in step 01 was **r_max = 12** (raw units), and
  γ = 0.99, so the bound is 12 / 0.01 = **1,200 raw**. With reward_scale 1/15 the network sees 0.8
  per step, so its own bound is 80. We log `q_abs_max_raw` = max|Q| / reward_scale, so every run is
  compared with the same line at 1,200.
- **The stage bonus is outside the bound.** Clearing a stage pays +500 once. It is not a per-step
  reward, so it adds at most 500 per stage still to be cleared. With the 2-1 guard an episode can
  clear at most 4 stages (1-1 to 1-4), so a looser bound is 1,200 + 4 × 500 = 3,200. A max|Q| above
  1,200 is therefore only alarming if no stage is being cleared.
- **The negative side.** The big negative rewards (about −30 for a lost life, −15 for a stall kill)
  end the learning episode (terminal), so they count at most once. We don't have a clean per-step
  minimum for *non-terminal* steps (step 01 only recorded the overall minimum), so we use the
  upper bound only.
- Why it matters: Q-learning without a target network can **diverge**, with |Q| growing without
  limit (PQN §3). A max|Q| far above any achievable return is the visible sign of that. Growth
  *towards* a realistic value is just learning.
- We keep the old column `q_abs_max_ratio` (max|Q| over its value at the first update), but it is
  misleading on its own: LN-off starts near 0.03, so "30x" was only ~0.9.

## `src/pqn.py` changes

- **`q_bound_raw(cfg)`** = r_max_raw / (1 − γ), written into every `updates.csv` row and into
  summary.json, so a plot can draw the line straight from the file. `r_max_raw = 12.0` is a config
  field with its source in the comment.
- **`updates.csv`** gains `q_abs_max_raw` and `q_bound_raw`.
- **`EpisodeLog`** was refactored so that a single env (DDQN) and the vector env (PQN) share it:
  - `start(i, info)` begins an episode in env i;
  - `record(i, reward, info, done, life_lost, env_steps)` handles one step of env i and writes the
    row when the episode ends;
  - the vector `step()` calls `record` for each env, using `real_info` to pick the finished step's
    info.

  It also counts end causes (`end_counts`). summary.json has `episode_end_counts` and
  `guard_events` (the 2-1 count). Omar: any non-zero guard count in final runs goes to Limitations.
  The test suite gives exactly the same numbers as before the refactor.

## `scripts/train_pqn.py`

- **`SMOKE_GRID`**: the list of 6 runs. The array index is the list position. This is the only
  place the mapping lives, and `--print-grid` shows it.
- **`config_from_args`**: either a grid entry or individual flags (`--no-layernorm`,
  `--reward-scale`, …) build a `PQNConfig`. Logs go to `runs/<experiment>/<name>/<seed>/`, for
  example `runs/pqn_smoke/ln_off_rs15/1/`.

## `scripts/ddqn_ref.py`

- The baseline must be logged like PQN, but `starter/train.py` must not change. As in step 02a, we
  set module attributes:
  - `INIT = None` (from scratch), `SEED`, `TOTAL_STEPS`, `OUT_DIR`;
  - `SNAPSHOT_EVERY = 250k`;
  - `EVAL_EVERY` above the budget, because the starter's `play_game` evaluation plays on past 1-4,
    into the held-out 2-1.

  We also give it a copy of `CONFIG` with `eps_start = 1.0`.
- **`train.make_env` is replaced** by `guarded_logged_env`, which builds the starter env and wraps
  it:
  - `LifeInfo` (for `life_lost`);
  - `HeldOutGuard`;
  - `LoggedEpisodes`, which feeds every step to `EpisodeLog`.

  `train_agent` looks `make_env` up in its own module at call time, so it gets ours. Its loop is
  untouched. `current_life(env)` still works through the wrappers, because the emulator is found
  via `env.unwrapped`.
- After training: `final.pt` via the starter's `save_policy`, and summary.json with the same
  fields as PQN's.

## The sbatch files

- **`slurm/pqn_smoke.sbatch`**:
  - `--array=0-5`;
  - each task gets 1 A100, 16 CPUs (one per env worker, the observed per-A100 cap) and 64 GB;
  - 20 min: the step-02b estimate is 9.3 min per 1M steps, so about 2x.
  - The task index goes straight to `--array-index`.
- **`slurm/ddqn_ref.sbatch`**: 1 A100, 4 CPUs (1 env), 32 GB, 3 h 45 min. 155.8 steps/s gives
  107 min, so about 2x.
- Risk: the PQN walltime has only a 2x margin over an *estimate* that ignored Python overhead per
  step (episode bookkeeping). If a task runs below about 833 steps/s, it times out after its
  checkpoints at 250k, 500k and 750k steps.

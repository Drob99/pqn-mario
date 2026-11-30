# Step 03b walkthrough: reading the PQN smoke runs

## Big picture

Step 03a trained PQN six times: LayerNorm on/off × reward scale 1/15 (2 seeds) or 1.0 (1 seed),
1M env steps each. A DDQN reference ran alongside. This step reads their logs and asks the
questions we **pre-registered** in PROJECT_LOG before plotting anything. Writing the criterion
first stops us from picking, after the fact, whichever difference happens to look interesting.

## `scripts/analyse_pqn_smoke.py`

- **`load_runs`** finds every `runs/pqn_smoke/<name>/<seed>/` and reads `updates.csv` and
  `episodes.csv` with the csv module (no pandas dependency).
  - It adds the DDQN reference if its `episodes.csv` exists, even while the job is still running.
    The script never needs the run to be finished, so it is cheap to re-run.
  - **`td_loss_raw = td_loss / reward_scale²`**: the loss is a *squared* error, so scaling rewards
    by s scales Q and targets by s and the loss by s². Dividing by s² puts all runs in the same
    units.
- **`windowed`**: episodes end at irregular env steps, and PQN finishes ~16x more episodes than
  DDQN per env step. So we average the episodes that *end* in each 20k-env-step window. That
  gives the same x axis (env steps, the budget unit) for both algorithms.
- **`plot_updates`**: max|Q| in raw units on a log axis, with the two bound lines from 03a:
  - 1,200 = r_max/(1−γ);
  - 3,200 = that plus 4 stage bonuses.

  Next to it, the raw TD loss and the pre-clip gradient norm.
- **`plot_episodes`**: rolling max_x and the share of episodes that clear 1-1. The second is needed
  because max_x restarts in each new stage (StageTracker).
- **`PQNGreedy` / `greedy_check`**:
  - `PQNGreedy` gives the PQN network the starter's policy interface (`reset`, `act`), with the
    previous action starting at NOOP.
  - `greedy_check` plays **one** greedy game from 1-1 with the starter's `run_game`, on the
    unshaped env (as `play_game` does) plus the 2-1 guard. The emulator is deterministic, so one
    greedy game is the whole answer.
  - It uses `final.pt`, or the newest snapshot if the run is still going.
- **`summary_rows`**: the end-of-training table. Each run's *last 100k env steps*; seeds side by
  side, never averaged.

## Results

See `results/smoke/pqn_smoke.md`.
- **Stability:** no run gets near the bound. LayerNorm makes no visible difference to stability
  (criterion (i) not met). But at reward scale 1.0 the gradients are 100–1000× the clip, so every
  update is clipped.
- **Learning:** the LN on/off gap (16) is tiny next to the seed-to-seed gaps (360, 858). Two seeds
  cannot separate an LN effect (criterion (ii) not met).
- **PQN vs DDQN:** per env step, DDQN is far ahead. It clears 1-1 in ~79% of episodes by 400k steps,
  while PQN cleared it once in 1M.

  The most likely reason is how much learning each env step buys:
  - DDQN: 1 update of 32 samples per env step;
  - PQN: 8 updates of 128 per 512 env steps, so 2 samples per step, 16x fewer.

  γ (0.9 vs 0.99) and PQN's fast ε decay are other candidates. None of these is tested yet.

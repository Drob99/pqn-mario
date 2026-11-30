# Step 03a-2 walkthrough: the PQN training loop

## Big picture

03a-1 built the learner: the network, λ-returns and one update. This step connects it to the 16
parallel Mario games and records what happens. One iteration of `train_pqn` is Algorithm 1's outer
loop:

```
collect_rollout  : 32 vector steps x 16 envs = 512 transitions   (Alg. 1 l.4-8)
max_q            : max_a Q(real s', a) for all 512, one forward   (bootstrap terms)
lambda_returns   : targets R_t, backwards in time                 (Alg. 1 l.10, App. B.4)
agent.update     : 2 epochs x 4 minibatches of 128                (Alg. 1 l.11-16)
log one row to updates.csv; save a checkpoint every 250k env steps
```

The step budget counts env steps **summed over envs**: each rollout adds 512.

## `src/vec_env.py`: `HeldOutGuard`

- With `one_stage=False` the game plays on past each flag, so an agent that clears 1-4 would train
  on 2-1, the held-out level. The guard looks at `info['world']`, `info['stage']` after every step.
  On entering 2-1 it sets `truncated = True` and `info['held_out_guard'] = True`.
- It **truncates** rather than terminates (Omar's decision). The episode was cut by us, not lost,
  so the learner still bootstraps from the value of the last state.
- `make_vec_env` wraps every game in it, so every trainer built on `make_vec_env` has the guard.
- Check: the pretrained policy started at 1-4 never cleared it in 3 tries, so we can't produce a
  real 2-1 entry cheaply. The test uses a 6-line fake env that reports 1-4 twice and then 2-1. The
  guard's flags must be `[False, False, True]`.

## `src/pqn.py`, the new parts in reading order

- **`PQNConfig`** gains `experiment` (logs go to `runs/<experiment>/<seed>/`), `start` and
  `checkpoint_every`.
- **`transition_flags(terminated, truncated, life_lost)`**: the two flags the λ-returns need.
  - terminal = the game ended **or a life was lost**. That is the starter's rule (`train.py`
    l.57–58): lives are not in the observation, so the agent should treat a death as the end of
    its future.
  - truncation = cut by the guard and not also terminal. Kept as a separate pure function so the
    test can check the three cases directly.
- **`EpisodeLog`**: one CSV row per finished episode.
  - One starter `StageTracker` per env gives max_x, the furthest stage and the stages cleared.
  - It also accumulates the **raw** return (before `reward_scale`), the length and the lives lost.
  - Infos of a step that ended an episode live in `final_info`. `real_info` (step 01) picks the
    right one for every env.
  - The end cause, in priority order:
    - `2-1_guard`;
    - `stall_kill` (`killed_by_stall`);
    - `game_over` (`lives == 255`, the step01 rule);
    - `other`.

    A lost life is not an episode end here (the game continues with the next life). It is counted
    in `lives_lost` and treated as terminal for learning.
- **`collect_rollout`**: 32 times:
  1. ε-greedy actions for all 16 envs from one batched forward pass;
  2. step the vector env;
  3. compute the flags;
  4. store (s, previous action, a, scaled r, terminal, truncation, **real** s').
     `real_next_obs` replaces the auto-reset frame with the true last frame of a finished episode.
     That frame is what the guard's truncation bootstraps from.
  5. Then the previous action becomes a, reset to 0 (NOOP) where an episode ended: the starter's
     rule.

  `state` (current obs and previous actions) is a dict that carries over to the next rollout, so the
  games never restart between rollouts.
- **`save_checkpoint` / `load_checkpoint`**:
  - Saved: the starter `save_policy` fields (`state_dim`, `action_dim`, `actions`, `agent_cfg`,
    `online_state_dict`), plus `use_layernorm` and `reward_scale`.
  - A later `submission/agent.py` can rebuild the network with `build_pqn_net` and expose
    `load_policy(path)` for `verify.py`.
  - `weights_only=True` on load: the file holds only tensors and plain values, as in the starter.
- **`train_pqn`**:
  - Builds the agent and envs, then loops until `total_steps`.
  - For the bootstrap it calls `max_q` on all 512 real next states, with the previous action set
    to a (the action taken before s'). That is one extra forward per rollout. The authors instead
    reuse the Q-values from acting, which works for them because every `done` is terminal there.
  - Each `updates.csv` row: env steps, TD loss, grad norm, mean and max |Q|,
    **max|Q| / max|Q| at the first update** (the growth measure the prediction is about), ε and
    steps/s.
  - At the end, `summary.json` holds the CLAUDE.md fields: config, commit, seed, total env steps,
    wall clock, steps/s and peak GPU memory.

## Tests added to `scripts/test_pqn.py`

- **`test_guard_and_flags`**: the fake-env guard check above, and the three flag cases:
  - guard-only → truncation;
  - guard + lost life → terminal;
  - game ended + guard → terminal.
- **`test_short_runs_and_checkpoint`**: 2,000 env steps on 4 envs (CPU), for LayerNorm on and off.
  - 16 updates (⌈2000 / 128⌉), all logged values finite;
  - the first ratio is exactly 1;
  - the trained checkpoint, saved again and reloaded, gives identical Q-values and keeps
    `use_layernorm` and `reward_scale`.

  Test runs go to `runs/test_pqn_ln{0,1}/`, which is git-ignored.

Observed (CPU, 2,048 steps):
- LN-on: max|Q| ratio 4.4, last TD loss 0.66;
- LN-off: ratio 30.4, last TD loss 0.49.

Far too short to mean anything, but the logging captures exactly what the prediction needs.

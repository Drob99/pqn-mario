# Step 07c: final-candidate runs at 5M (baseline, method, ablation)

## Big picture

The group has not chosen the paper or the budget B yet. If it chooses PQN with B ≤ 5M, these nine
runs are the experiment:

| role | what | seeds |
|---|---|---|
| baseline | starter DDQN, unchanged, from scratch | 0, 1, 2 |
| method | pqn_mario with LayerNorm (Table-5 clipping at 10) | 0, 1, 2 |
| ablation | the same with LayerNorm off | 0, 1, 2 |

All runs are 5M env steps (summed over envs), with snapshots every 250k.

Why one 5M run per seed, rather than a separate run for every budget we might choose:
- The snapshot at step b *is* the model a b-step run would have produced, provided nothing in
  training looks at the total budget.
- So the step's first job was to **check that claim**.
- The second was to **write the ablation criterion down and commit it before submitting**
  (bd48de8).

## Checking that a cut run equals a shorter run

A training run can "know" its budget in two usual ways: an ε schedule given as a fraction of the run,
or a learning-rate decay to zero at the end. Neither happens here.

**Starter DDQN.**
- `DDQNAgent.epsilon(step)` returns `max(eps_end, eps_start · eps_decay^step)`.
- `train.CONFIG` sets eps_decay = 0.99999, and `ddqn_ref.py` sets eps_start = 1.0 (from scratch).
- The formula has no total-steps term. ε reaches its 0.05 floor at step ⌈ln 0.05 / ln 0.99999⌉ =
  299,572, whatever the budget.
- Adam is built once with a fixed lr and no scheduler. `TOTAL_STEPS` is only the loop bound.

**PQN.**
- `epsilon(env_steps, cfg)` uses `cfg.eps_decay_steps or cfg.eps_decay * cfg.total_steps`. pqn_mario
  sets `eps_decay_steps = 300_000`, so the second form, which *would* depend on the budget, is never
  used. That is why step 07 added the field.
- Adam has a fixed lr. `total_steps` is only the loop bound.

### `scripts/test_pqn.py`: `test_budget_independence`

- Builds the pqn_mario config twice, with budgets of 1M and 5M, and checks that ε is identical at
  steps 0, 150k, 299,999, 300k, 1M and 4.9M.
- Runs two updates and checks that the optimizer's lr is still `cfg.lr` (no scheduler has touched
  it).
- For DDQN, it reads the starter's `train.CONFIG` and computes where the floor starts, 299,572. It
  checks that ε equals 0.05 there and is above it one step earlier.
- A small lesson from writing it: 1.0 + 1.0 × (0.05 − 1.0) is 0.050000000000000044 in floating
  point, so the test compares with `math.isclose`, not `==`.

## Code and job scripts

### `scripts/train_pqn.py`: `CAND5M_GRID`

The pqn_mario settings (`MARIO`), LayerNorm on/off × seeds 0, 1, 2. It is built with a comprehension,
so the six entries cannot drift apart. The index mapping is printed by
`--grid cand5m --print-grid`:

| task | run |
|---|---|
| 0–2 | LN on, seeds 0, 1, 2 |
| 3–5 | LN off, seeds 0, 1, 2 |

There is no `max_grad_norm` override, so the default of 10 applies (Table 5's clipping).
`checkpoint_every` keeps its default, 250k.

### `slurm/cand5m_pqn.sbatch`

- A copy of `pqn_mario.sbatch` with `--array=0-5`, `--grid cand5m`, 5M steps and 3 h.
- Walltime: the slowest measured run of this config was 834 steps/s, so 5M takes about 1.7 h.

### `slurm/cand5m_ddqn.sbatch`

- Runs `scripts/ddqn_ref.py`, unchanged since step 03a: the starter `train_agent` with only module
  attributes changed. Those changes are:
  - INIT = None and eps_start = 1.0 (from scratch);
  - the env wrapped with the 2-1 guard and the episode logger;
  - EVAL_EVERY > budget, because the starter's evaluation would play on into 2-1;
  - SNAPSHOT_EVERY = 250k.
- Task i is seed i, and the log line prints `seed=`.
- Walltime: the slowest measured DDQN was 128 steps/s, so 5M takes 10.9 h; the script asks for 16 h.

## The pre-registered criterion, in plain words

For each run:
- take the episodes that ended in each 100k-step window and compute the share that cleared 1-1;
- average the five windows from 4.5M to 5M; call that m.

LN-on wins if both hold:
- it beats LN-off **seed for seed** (all three pairs);
- the difference of the condition means exceeds the larger spread (max − min) among the three seeds
  of either condition.

Two things about this rule:
- The second condition stops a difference smaller than the seed noise from counting.
- A window share averages hundreds of episodes. That is why it replaces "first clear", which was one
  episode in step 07b.

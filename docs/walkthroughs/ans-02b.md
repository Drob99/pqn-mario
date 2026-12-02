# ans-02b: the update-count test for Experiment C

## Big picture

Experiment C (`docs/preregistration.md` §g) asks whether more data reuse is worth its compute. It compares
E = 2, 4 and 8 update epochs at the same 5M env-step budget. The verdict is per env step. The secondary,
descriptive plots put S against two compute axes: wall-clock hours, and optimizer updates computed as
(env steps / 512) × 4E. The second axis is a formula, not a logged number. If `PQNAgent.update` took a
different number of steps, or reused some transitions more than others, that axis and our §7.3 cost
argument would be wrong without anyone noticing. This step checks the formula by **watching the code run**.
`src/pqn.py` is not changed.

## How one update phase works (src/pqn.py)

The loop in `train_pqn` (lines 247–255), once per iteration:

1. `collect_rollout` steps 16 envs for T = 32 steps and returns tensors of shape (32, 16, ...). For example,
   `obs` is (32, 16, 4, 64, 84) uint8: 32 steps × 16 envs × 4 stacked frames of 64 × 84.
2. `flat` reshapes each tensor to (512, ...). So 512 = 16 × 32 transitions, and `obs` becomes
   (512, 4, 64, 84).
3. `lambda_returns` makes one target per transition: `targets` has shape (32, 16), flattened to (512,).
4. `agent.update(obs, prev, actions, targets)`, lines 106–131 (PQN Algorithm 1, lines 11–16):
   - `for _ in range(num_epochs)`: E passes over the same rollout;
   - `torch.randperm(512).chunk(4)`: a fresh random order of the 512 indices, cut into 4 minibatches of
     128 indices each. A permutation contains every index exactly once, so each epoch uses every transition
     exactly once;
   - per minibatch: forward pass on (128, 4, 64, 84) → Q (128, 8); TD loss against `targets[idx]` (128,);
     backward; clip; **one `optimizer.step()`**.

   That makes E × 4 optimizer steps per rollout: 8, 16 and 32 for E = 2, 4 and 8. Each transition is used
   E times in total.
5. Back to step 1. The next phase collects a new rollout.

## The test file: tests/test_update_count.py

Run: `PYTHONPATH="starter;." .venv/Scripts/python tests/test_update_count.py` (on Linux, use `:` instead
of `;`). It runs on CPU in about 9 s, with no Mario env. It follows the plain-assert style of
`scripts/test_pqn.py`, because pytest is not in the pinned packages.

- **`synthetic_rollout(seed)`** builds what `train_pqn` would pass to `update`: random uint8 frames
  (512, 4, 64, 84), random previous and taken actions (512,) and random targets (512,). The trick: the index
  i of each transition is written into its first two pixels, as i // 256 and i % 256. The network sees
  those pixels, so we can tell **which** transitions went into each minibatch without touching
  `src/pqn.py`.
- **`ids_of(frames)`** reverses that encoding.
- **`run_one_update(config_name)`** builds a `PQNAgent` from the **real** Experiment C config
  (`scripts/train_pqn.py` `CONFIGS`: `pqn_epochs2`, `pqn_epochs4` and `pqn_mario` with E = 8), with the
  device set to CPU. It first asserts the premise: 16 envs, 32 steps, 4 minibatches. Then it replaces two
  methods **on this one agent only**:
  - `optimizer.step` with a wrapper that adds 1 to a counter and calls the real step. This is the count
    the task asks for, made while the code runs;
  - `net.forward` with a wrapper that records the transition ids of its input and calls the real forward.

  Setting an attribute on an instance shadows the class method, so no other object is affected. It then
  calls `agent.update` once.
- **`test_steps_and_coverage`**, for each E:
  - the step count equals 4E (8 / 16 / 32);
  - one forward per step, and each minibatch has 128 transitions;
  - each group of 4 consecutive minibatches (one epoch), sorted, equals 0..511. So no transition is
    missing or repeated within an epoch.
- **`test_no_stored_rollout`**: the agent's attributes are exactly `cfg`, `state_dim`, `action_dim`, `net`
  and `optimizer`. There is no buffer.

### Does the next update phase use a new rollout?

A direct test would need `train_pqn`, which builds the Mario vector env inside the function. The task allows
an argument instead in that case:
- `update` only sees the tensors passed to it, and the agent stores no data between calls
  (`test_no_stored_rollout` checks this).
- `train_pqn` calls `collect_rollout` at the top of every loop iteration and passes that new `r` to
  `update`.

So each phase trains on the 512 transitions collected just before it, and on nothing older. This is PQN's
on-policy design: no replay buffer (PQN §4).

## Checks run

1. The test passes (output in `docs/status/ans-02b.md`).
2. **It can fail.** In a one-off run, I set `num_epochs = 3` on `pqn_epochs2` in memory. The test stopped
   with `AssertionError: ('pqn_epochs2', 12, 8)`: it saw 12 steps where 8 were expected.

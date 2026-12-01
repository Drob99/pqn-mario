# Step 06a walkthrough: overnight decision runs

## Big picture

Two open questions block choosing the paper:
1. **Why does PQN learn so much less per env step than DDQN** (step 03b)? We test the three
   suspects one at a time, each a pure config change from the smoke setting (LN on, reward scale
   1/15):
   - v1 **reuse:** 8 epochs instead of 2. Each transition is used for 8 gradient steps, which is
     4x more gradient samples per env step.
   - v2 **gamma:** γ = 0.9, the starter DDQN's value.
   - v3 **eps:** ε decays 1.0 → 0.05 over 300k steps (≈ the starter's 0.99999^step) instead of
     1.0 → 0.001 over 100k.
2. **Does Explore-Go do what it claims, generalise to unreachable contexts?** We train starter DDQN
   with and without an exploration phase, then evaluate both on **3-1**.
   - 3-1 is a validation stage that training can never reach, because the 2-1 guard ends any
     episode entering world 2.
   - It is not the held-out 2-1.
   - The stage, the evaluation protocol and the predictions were logged and committed (a2fc038)
     before any code.

## `scripts/train_pqn.py`: `DIAG_GRID`

Grid entries are now "a run name + the `PQNConfig` fields that differ from the defaults", so a
variant is one line and its single change is visible. `--grid diag` selects it. `BASE` holds the
smoke settings shared by all variants. `eps_decay = 0.3` means 30% of the 1M run, i.e. 300k steps.

## `scripts/ddqn_explore_go.py`

- **Same trick as `ddqn_ref.py`:** the starter's `train_agent` runs unchanged, and we replace two
  module attributes:
  - `train.make_env` returns the wrapped env;
  - `train.DDQNAgent` builds the starter's agent and keeps a reference to it.

  The second is needed because the run stops by **exception**, and `train_agent` keeps the agent as a
  local variable.
- **Wrapper stack, inside out:**
  1. `make_env`;
  2. `LifeInfo` (lost lives);
  3. `HeldOutGuard` (2-1);
  4. `ExploreGo` (k ~ U{0..136} uniform-random steps inside `reset`, step 05);
  5. **`CountedBudget`**: adds up agent steps and the exploration steps reported by each reset. When
     the sum reaches the budget it raises `BudgetReached`;
  6. `LoggedEpisodes` writes episodes.csv. Its `env_steps` column is the counted total here, so
     plots compare runs at equal counted steps.
- **Why count exploration steps:** the project's rule is the same env-step budget for every
  condition (Omar, step 02b). The paper doesn't count them, and Explore-Go §4 says itself that the
  method "does reduce the sample efficiency".
- The script catches `BudgetReached`, saves `final.pt` with the starter's `save_policy`, and writes a
  summary with agent and exploration steps separately.

## `scripts/eval_validation.py`

- For each final checkpoint (DDQN seeds 0 and 1, DDQN + Explore-Go seeds 0 and 1): 20 episodes on 3-1
  and 20 on 1-1.
  - `one_stage=True`: an episode ends at the flag or the first death.
  - `shaped=False`: like the grader, no stall kill.
- **Why ε = 0.05:** the emulator is deterministic, so a greedy policy would play the same episode
  20 times. A little randomness gives a distribution, from which we report mean, std, min/max and
  completion rate.
- `EpsilonGreedy` passes the action actually taken as the next "previous action", as the network
  saw in training.

## The jobs

- **`pqn_diag.sbatch`:** 6 tasks, 45 min each.
- **`ddqn_family.sbatch`:** 3 tasks: Explore-Go seeds 0 and 1, plain DDQN seed 1. 4 h 30 min each,
  ≈ 2x the measured 132 steps/s.
- **`eval_validation.sbatch`:** CPU only, started by Slurm only after the DDQN reference *and* all
  family tasks finish successfully (`afterok`).

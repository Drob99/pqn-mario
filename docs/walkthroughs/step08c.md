# Step 08c: Variation 1, λ-returns vs one-step targets

## Big picture

PQN has two ideas that the paper credits for its results:
- LayerNorm (tested by the ablation in 08a);
- λ-returns (tested here).

This step runs the method again, changing exactly one number: λ = 0.65 → λ = 0. The method runs
from step 07c are the λ = 0.65 arm, so only 3 new runs are needed. Abdou analyses them, using the
same rule as the ablation. This step pre-registers, verifies and submits; it does not analyse.

## What λ does (PQN §4, `src/pqn.py` `lambda_returns`)

The target for step t mixes two estimates of the future.

- **One step ahead.** r_t + γ max_a Q(s_{t+1}, a). It trusts the network's guess right after one
  reward.
- **Further ahead.** r_t + γ R_{t+1}. It uses the next target, which itself contains r_{t+1},
  r_{t+2}, …

The recursion is R_t = r_t + γ[λ R_{t+1} + (1 − λ) max_a Q(s_{t+1}, a)]:
- with λ = 0, only the one-step term is left, which is ordinary Q-learning;
- with λ = 0.65, a reward k steps later still reaches R_t with weight (γλ)^k.

**Why it might matter in Mario.** A bad jump is punished when Mario lands in the gap, several frames
later. With one-step targets, that penalty creeps backwards one step per update. With λ-returns it
reaches the jump in one go.

## Code (config only)

- **`scripts/train_pqn.py`: `VAR_LAMBDA_GRID`.**
  - Three entries: the method's settings (`MARIO`, LayerNorm on) plus `'lam': 0.0`, for seeds 0, 1
    and 2.
  - It is registered as `--grid var_lambda`. `--print-grid` shows indices 0–2.
  - Built the same way as `CAND5M_GRID`, so the only difference is the `lam` key.
- **`slurm/var_lambda.sbatch`.**
  - A copy of `cand5m_pqn.sbatch` with 3 tasks, the new grid and the experiment `var_lambda`.
  - Logs go to `runs/var_lambda/lam0/<seed>/`.
  - Walltime is 3 h. λ does not change the cost of a step: the backward loop runs either way. The
    slowest method run took 1.6 h.

## How it was checked

1. `--print-grid`: three tasks with `lam: 0.0` and seeds 0, 1, 2. The settings are otherwise
   identical to cand5m ln_on.
2. `test_pqn.py` → `PQN_TESTS_OK`. It includes `test_lambda_zero_is_one_step`: on random rewards,
   Q-values, terminals and truncations (32 × 16), `lambda_returns(..., γ = 0.99, λ = 0)` equals
   r + γ(1 − terminal) max Q exactly. At λ = 0, a truncation (the 2-1 guard) changes nothing, because
   the chained term has weight 0.
3. A 2,000-step run of task 0 on the CPU (2,048 steps, finite, no guard events).
   - Its `summary.json` config was compared key by key with `cand5m_pqn/ln_on/0`. Only `lam`
     differs, plus the expected `total_steps`, `device` and `experiment`.
   - This proves that `lam` reaches `PQNConfig` and that nothing else drifted. The check run was
     deleted afterwards.
4. The criterion was committed (8b96cd3) before `sbatch`.

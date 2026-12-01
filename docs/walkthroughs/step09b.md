# Step 09b: pre-registering Experiments B and C

## Big picture

The group adopted three experiments from Selim's proposal. Each one questions one design choice of
PQN:

| exp. | question | runs | who |
|---|---|---|---|
| A | Where does LayerNorm matter? | §c, step 11 | Selim's switch, Omar runs |
| B | Is λ = 0.65 really the best λ? | 4 new λ × 3 seeds | Abdou's account |
| C | Is reusing each rollout 8 times worth it? | E = 2, 4 × 3 seeds | Omar's account |

As in step 09, the rules come first: the criteria, predictions and priority order were committed
before any of these runs started. The configs are code, so they get a test.

## `docs/preregistration.md` §f–§j (appended; §a–§e untouched)

- **The two-sided criterion.** In 08a the question was one-directional ("is LN better?"). For a
  sweep, a variant could be better *or* worse than the method. So the same rule is applied in both
  directions, and if neither direction holds the verdict is "no difference".
- **§f, λ = 1 is not Monte Carlo.** PQN computes returns inside a 32-step rollout and bootstraps
  from max Q at its end. So even λ = 1 stops after at most 32 steps. This matters when comparing
  with textbook claims about λ = 1.
- **§g, why per env step is primary.** The project's budget is env steps (CLAUDE.md: the same step
  budget for every condition). Fewer epochs means fewer gradient steps per env step, so
  E = 2 runs are cheaper in wall-clock time. That trade-off is real, but it is reported as
  descriptive curves, not as the verdict.
- **§i, priority.** If time runs out, which runs to drop is decided now, by tier. Dropping a run
  after seeing partial results would be cherry-picking. Every started run is reported.

## `scripts/train_pqn.py`: `CONFIGS`

- Before this step, a "config" was an entry of a grid. Now each condition id has a named config:
  - `pqn_mario` is the method;
  - each variation is written as `{**CONFIGS['pqn_mario'], '<field>': value}`.

  Because of that construction, a variation *cannot* silently differ in a second field.
- The grids for B and C are built from these configs, in §i order. The sbatch task index therefore
  follows the priority.

## `scripts/test_pqn.py`: `test_variation_configs`

It builds each config as a full `PQNConfig` (defaults included) and lists the fields that differ
from `pqn_mario`. The list must be exactly the one field the condition is about, with the right
value.

It also pins two facts:
- `pqn_mario` is exactly what the cand5m method runs used;
- `pqn_lambda0` is exactly what the step-08c runs used.

So the new arms compare against the runs that already exist.

## Dry run: optimizer steps per update

- One update phase loops `num_epochs` times over the 512 transitions. Each pass is split into 4
  random minibatches of 128.
- Wrapping `optimizer.step` with a counter gives +8, +16 and +32 for E = 2, 4 and 8.
- Ans turns this into the permanent test (`tests/test_update_count.py`).

## `slurm/var_epochs.sbatch`

- It is a copy of `cand5m_pqn.sbatch`. Only the job name, grid, output folder and `%6` throttle
  differ (checked with `diff`).
- The throttle comes from the per-user limits: 24 GPUs and 1,300 CPUs. Six tasks need 6 GPUs and
  72 CPUs, so all of them can run at once.
- The commit is recorded at start: in the `START` line, and in `summary.json` since step 09.

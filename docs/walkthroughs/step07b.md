# Step 07b: pre-flight verdicts, and a gradient-clipping stress test

## Big picture

Step 07 launched the PQN configuration we would actually use ("pqn_mario": reward × 1/15, 8 epochs,
ε 1.0 → 0.05 over 300k steps), with LayerNorm on and off. This step does two things.

1. **Judges those runs** with the rules written down before they ran (commit 777f8da), using the
   same tools and axes as 06b.
2. **Asks whether gradient clipping hid LayerNorm's effect.**
   - PQN's argument for LayerNorm (Theorem 2) is about plain TD updates. Table 5 also clips every
     gradient to norm 10, and our pre-clip norms are 10–100, so nearly every update is clipped.
   - A clipped update cannot be large, so clipping alone might keep the LN-off network stable.
   - The stress test turns clipping off and looks again: 2 × 2 = LayerNorm × clipping.

Order matters, as in 06b:
- the criterion was committed (dfc2a69) before any code;
- the code was committed (365c5d4) before submission;
- the analysis came last.

## Code

### `src/pqn.py`

- **`PQNConfig.max_grad_norm: float | None`.** None means no clipping.
  - `update` still calls `clip_grad_norm_`, with `max_norm = math.inf`.
  - That function always returns the total norm *before* clipping and rescales only if the norm is
    above `max_norm`, which never happens with infinity.
  - So the log keeps the same meaning (pre-clip norm) and nothing else changes.
- **Clean non-finite stop in `train_pqn`.**
  - After each update's row is written to updates.csv, the loop checks that every logged value is
    finite (`math.isfinite`). If not, it records `stopped_at`, prints the values, and breaks.
  - Envs are still closed and summary.json is still written, now with `stopped_nonfinite_at`.
  - `final.pt` is not saved: a NaN network is not a model.

  Divergence is the event the stress test looks for, so it must end in a readable record, not a
  traceback.

### `scripts/train_pqn.py`

- `STRESS_GRID = [dict(run, max_grad_norm=None) for run in MARIO_GRID]`: the same four tasks, one
  change.
- `dict(run, ...)` makes copies, so `MARIO_GRID` itself is unchanged; `--print-grid` confirms it.

### `scripts/test_pqn.py`: `test_no_clipping_and_nonfinite_stop`

1. **No clipping equals an unreachable clip.**
   - Three agents start from the same seed: `None`, `1e12` and `1e-3`.
   - After one update, `None` and `1e12` have identical weights; `1e-3` differs.
   - This shows that None really means "no clipping", while a real clip changes the step.
2. **Forced divergence stops cleanly.** With lr = 10⁶ and no clipping:
   - the run goes NaN after the first update (128 steps);
   - `stopped_nonfinite_at` is set and there is no `final.pt`.

### `scripts/analyse_pqn_smoke.py`: `load_runs(..., prefixed=...)`

`pqn_mario` and `pqn_stress` both name their runs `ln_on` / `ln_off`. Prefixing gives
`mario_ln_on`, `stress_ln_off`, … so the two can share one plot and table. There are new colours for
these four names. Earlier steps are unaffected, because the default is no prefix.

### `scripts/analyse_preflight.py`

Read it top to bottom.

- **`run_facts`** gives every per-run number the criteria need:
  - max |Q| raw over the whole run and over the last 100k;
  - TD loss in the first and last 100k (for "grows without settling");
  - grad norms;
  - first 1-1 clear and clear share;
  - mean max_x;
  - the non-finite stop.

  `nanmax`/`nanmean` keep a diverged run's last NaN row from hiding its earlier values.
- **`preflight_verdict`**: LN-on, both seeds, first clear < 400k AND last-100k share ≥ 0.5.
- **`ln_criterion_03b`**: the 03b rule as written.
  - (i) LN-off whole-run max |Q| raw > 1,200.
  - (ii) The gap between condition means of last-100k max_x exceeds the seed gap of *each*
    condition (the stricter reading).
  - It reports its parts, so a reader can see which one triggered.
- **`stress_verdict`**: the dfc2a69 rule.
  - LN-off above 1,200 or non-finite in ≥ 1 seed, AND LN-on at or below 1,200 and finite in both.
- **`two_by_two`**: one row per (LayerNorm, clipping) cell, "seed 0 / seed 1" in each column.
- **`main`**:
  - plots `pqn_preflight_*` (mario vs v1, v3, DDQN) and, once the stress runs exist,
    `pqn_stress_*` (mario vs stress, plus DDQN);
  - writes `preflight.md` / `preflight.json`.

## How to read the results

**Why max_x points the wrong way.** The starter's `StageTracker` resets max_x when a new stage
starts. An episode that clears 1-1 and dies early in 1-2 reports a *small* max_x. So the more often
a run clears 1-1, the lower its mean max_x can look. Here LN-on clears more and has the lower max_x.
The clear share is the measure to trust; max_x is reported because the pre-registered criterion
uses it.

**Fragile criteria.** A criterion such as "max |Q| ever exceeds 1,200" can flip on a single
minibatch. Here exactly one of 1,954 updates crossed it (1,241). We apply the rule as written and
say how close it was. We don't change it after the fact.

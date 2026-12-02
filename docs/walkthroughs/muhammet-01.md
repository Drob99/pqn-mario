# muhammet-01: held-out evaluation plan (no code)

Done inside interactive allocation job `56918316` on `cn511-25` (8 CPUs, 32G, no GPU),
from `/ibex/user/annayem/pqn-mario` at `5b2d4bc` (`origin/main`). Branch: `muhammet/eval-heldout`.
`CLAUDE.md` is not in the clone (Omar sends it on WhatsApp; git-ignored).

## 1. Environment

- Venv already present under this Ibex clone (README setup from earlier); `source scripts/env.sh`.
- `python starter/mario_env.py` → `MARIO_ENV_OK`.

## 2. What to reuse (no copies)

| Need | Reuse |
|---|---|
| Env + episode loop | `starter/mario_env.py`: `make_env`, `run_game`, `StageTracker` |
| PQN / dual loader | `submission/agent.py` `load_policy` (PQN and DDQN; records `use_layernorm`) |
| DDQN-only loader | `starter/agent.py` `load_policy` (fallback; not required if submission loader is used) |
| Alternate PQN load | `src/pqn.py` `load_checkpoint` → `PQNAgent` (training object; prefer `submission/agent.py` for the policy interface) |
| Closest prior eval | `scripts/eval_validation.py` (step 06a): `make_env(..., one_stage=True, shaped=False)` + `run_game`, but on **3-1**, with ε = 0.05. Held-out needs **2-1**, **greedy**, and **fixed no-op starts**, so the loop pattern is reusable, not the script itself. |
| Protocol / paths | `docs/preregistration.md` §d + §j; `docs/conditions.md`; `docs/checkpoint_access.md` |

There is no `scripts/eval_robustness.py` in this tree. The existing eval entry point is
`scripts/eval_validation.py`.

## 3. Explanations

### `run_game` and `StageTracker`

- `run_game` resets the env and policy, then steps until `terminated`/`truncated` or
  `tracker.finished`. It returns `stages_cleared`, `max_x`, `last_stage`, `steps`.
- `StageTracker.max_x` is the furthest accepted x in the **current** stage. On a stage change it
  resets to 0. Raw `x_pos` is unwrapped; a jump of more than 20 px is held for one frame and only
  accepted if the next frame agrees (animation / stage-change glitch).
- `stages_cleared` is the number of distinct stages that completed (flag get, with bookkeeping for
  missed completion frames). On held-out 2-1 with `one_stage=True`, completion means
  `stages_cleared ≥ 1` (cleared 2-1).
- `one_stage=True`: FastMario gets a target stage; the episode ends at the flag **or the first
  death** (one life), so one death does not continue with the remaining lives.

### `shaped=True` vs `shaped=False`

- `shaped=True` (training default): course reward plus training bonuses and the stall kill.
- `shaped=False` (evaluation): those bonuses and the stall kill are off. Held-out and `verify.py`
  use unshaped reward so distance / completion are not inflated by training shaping.

### Determinism and no-op starts

- The NES emulator is deterministic. A greedy policy with a fixed previous-action start (NOOP)
  therefore replays the same trajectory every time.
- Without no-op starts, K = 10 episodes would be 10 copies of one number. Episode 0 has **no**
  no-ops (what a deterministic grader sees). Episodes 1..9 prepend a fixed `n_i` NOOPs
  (`docs/preregistration.md` §d), verified here as `[28, 19, 9, 22, 13, 16, 2, 11, 22]`.

## 4. NOOP index

- `COURSE_MOVEMENT[0] == ['NOOP']`.
- Loaded Omar checkpoint
  `/ibex/user/abdaob0b/cs224-mario/runs/cand5m_pqn/ln_on/0/checkpoints/final.pt`:
  `actions[0] == ['NOOP']`, index **0**. Same for a DDQN final. The harness must assert this on
  every load.

## 5. Checkpoint access (`ls` only; nothing copied)

Prefix: `OMAR=/ibex/user/abdaob0b/cs224-mario`.

- `ls /ibex/user/abdaob0b` → Permission denied (traverse-only ACL; expected).
- Full paths under `$OMAR/runs/...` are readable.

Checked (all present):

```
$OMAR/runs/cand5m_pqn/ln_on/{0,1,2}/checkpoints/final.pt
$OMAR/runs/cand5m_pqn/ln_off/0/checkpoints/final.pt
$OMAR/runs/cand5m_ddqn/0/checkpoints/final.pt
$OMAR/runs/var_lambda/lam0/0/checkpoints/final.pt
$OMAR/runs/var_epochs/e2/0/checkpoints/final.pt
$OMAR/runs/var_epochs/e4/0/checkpoints/final.pt
```

Also present for §d curves: 20 `step_*.pt` per seed for `cand5m_pqn/ln_on/{0,1,2}` and
`cand5m_ddqn/{0,1,2}`. Finals for Omar's Experiment B arms under `$OMAR/runs/var_lambda/lam{035,050,090,100}/`
exist for seed 0 at least (job 56893916). `var_lnplace/...` and `$OMAR/submission/final.pt` are
still missing (planned / not fixed yet).

Own clone under `/ibex/user/annayem/pqn-mario` has Experiment B finals from job 56891603, but
§d/§j evaluation should use Omar's paths from `docs/checkpoint_access.md` unless Omar says
otherwise. Do not copy checkpoints.

## 6. Plan for muhammet-02 (signatures and sizing; no implementation here)

### Functions

```text
evaluate(checkpoint_path, loader, stage, episodes, noop_seeds) -> list[dict]
  # loader(path) -> policy with .actions / .reset() / .act(obs)
  # stage: develop/test on '1-1' only until "submission fixed"; 2-1 only for untrained smoke
  # episodes: K (10 in §d); noop_seeds: episode 0 -> 0 no-ops; i=1..9 -> n_i from §d
  # each row: condition, seed, env_steps, checkpoint, episode, n_noops, max_x, completed, steps, wall_s

class NoopStartPolicy:
  # wrap a policy; first n acts are action index of ['NOOP']; then delegate; reset() resets both

random_policy_rows(...) -> list[dict]
  # condition='random'; actions from np.random.default_rng(2000 + i) per episode i

write_heldout_csv(rows, path)          # results/heldout/heldout_2-1.csv schema above
summarize(rows) -> write summary.csv + report/tables/heldout.tex (booktabs)
```

CLI reads condition ids and checkpoint lists from `docs/conditions.md` /
`docs/checkpoint_access.md` (Omar paths). Assert NOOP index 0 after every load.

### Tests (`tests/test_eval_heldout.py`)

- NoopStartPolicy emits exactly n NOOPs, then delegates.
- For one checkpoint on **1-1**, episode 0 equals a direct `run_game` (same `max_x`, `steps`).
- CSV schema matches the task file.
- **2-1** env builds and runs a few steps with an **untrained** network only (blind rule).

### Dry run / job sizing (muhammet-02)

- On **1-1** only: 2 checkpoints × 3 episodes; measure wall time per episode.
- Full §d + §j cost estimate (order of magnitude):
  - curves: `pqn` + `ddqn` → 2 × 3 seeds × ~20 steps × 10 episodes;
  - finals: `pqn_noln`, `pqn_lambda0`, λ ∈ {0.35,0.5,0.9,1}, `pqn_epochs{2,4}`, and LN-placement
    arms if present → about 3 × 10 episodes each;
  - plus random reference (10 episodes).
  - Roughly ~1.3k–1.5k episodes. At ~T seconds/episode from the dry run → CPU-hours for
    `slurm/eval_heldout.sbatch` (CPU array over conditions × seeds). **Do not submit** in
    muhammet-02; ask before submitting in muhammet-03.

### Blind rule

No 2-1 number from a trained checkpoint until Omar posts `submission fixed at <hash>`. Develop and
time on 1-1; 2-1 only with an untrained net until then.

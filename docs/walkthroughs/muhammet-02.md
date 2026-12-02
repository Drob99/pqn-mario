# muhammet-02: held-out evaluation harness (1-1 only)

Branch `muhammet/eval-heldout`. Work done inside allocation job `56918316` on `cn511-25`.
No trained checkpoint was evaluated on 2-1. No job array was submitted.

## What was added

| file | role |
|---|---|
| `scripts/eval_heldout.py` | `NoopStartPolicy`, `evaluate`, random reference, CLI, CSV + summary + `heldout.tex` |
| `tests/test_eval_heldout.py` | no-op count, episode-0 == `run_game` on **1-1**, CSV schema, **2-1** action and observation spaces |
| `slurm/eval_heldout.sbatch` | CPU array `0-36` over conditions × seeds + random; **not submitted** |

## Design choices

- **Loader.** `submission/agent.py` `load_policy` via `importlib` (explicit file path) so
  `starter/agent.py` is not shadowed. `src/` is on `sys.path` because that file imports `pqn_net`.
  One loader covers PQN and DDQN.
- **Reuse.** `make_env` / `run_game` from `starter/mario_env.py`. No second env loop.
- **Checkpoints.** Read in place from `HELDOUT_RUNS_ROOT` (default Omar's
  `/ibex/user/abdaob0b/cs224-mario/runs`). Curves (`pqn`, `ddqn`): all `step_*.pt`. Other
  conditions: `final.pt` only. Missing folders (e.g. `var_lnplace`) are skipped with a printed note.
- **NOOP.** Asserted index 0 on every load. `n_i` table matches §d: `[0, 28, 19, 9, 22, 13, 16, 2, 11, 22]`.
- **CSV schema.** `condition, seed, env_steps, checkpoint, episode, n_noops, max_x, completed, steps, wall_s`.
- **Array.** 12 conditions × 3 seeds + `random` = 37 tasks (`--print-tasks`).

## Verification

```
python tests/test_eval_heldout.py   # EVAL_HELDOUT_TESTS_OK
```

Dry run on **1-1** (allowed): `pqn` seed 0, 2 early checkpoints × 3 episodes → 6 rows in
`results/heldout/dry_1-1/` (local only; not the official 2-1 CSV). Also timed `final.pt` on 1-1:
~0.7–2.0 s/episode when the agent clears quickly.

## Full-job size (for muhammet-03; do not submit yet)

- ~1 450 episodes if 8 final-only conditions exist (skip LN-placement if absent), plus curves.
- At ~1–5 s/episode on 1-1: well under 2 CPU-h serial; heaviest array task is a curve seed
  (20 checkpoints × 10 episodes). `--time=02:00:00` on the sbatch leaves margin if 2-1 episodes
  run longer.
- **Ask before `sbatch`** after Omar posts `submission fixed at <hash>`.

## Blind rule

The blind rule reserves all network runs on 2-1 for the final evaluation in muhammet-03. The test constructs the 2-1 environment and checks its action and observation spaces.

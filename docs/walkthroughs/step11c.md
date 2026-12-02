# Step 11c: a supplementary DDQN baseline with γ = 0.99

## Big picture

Our method (PQN) uses γ = 0.99, and the official baseline (the unchanged starter DDQN) uses γ = 0.9. The
discount sets how far ahead the agent values reward: 0.9^10 ≈ 0.35, but 0.99^10 ≈ 0.90. So part of any
PQN–DDQN gap could be the discount rather than the algorithm.

`ddqn_g099` is the starter DDQN with only γ changed. It answers "how much of the gap is γ?"
- It is **supplementary**: the official baseline is still `ddqn` (γ = 0.9), as the course defines it.
  `ddqn_g099` is shown next to it, never in its place.
- What it reports, and the prediction, were frozen in `docs/preregistration.md` §k **before** any code or
  run (commit 5adc884).

## The theory-audit rows (item 0)

- Omar read three rows from the paper on his Mac.
- The fourth (how the authors treat a lost life) is in their code, not the paper. purejaxql's
  `pqn_atari.yaml` sets `episodic_life: True`, and envpool then ends the episode for learning when a life
  is lost. That is the same thing our `life_lost → terminal` does.
- The file was fetched as raw text at a fixed commit (47af6d7), so the line numbers stay valid.

## `scripts/ddqn_ref.py`: one optional argument

```python
def configure_starter(total_steps, seed, run_dir, gamma=None):
    ...
    overrides = {'eps_start': 1.0} | ({} if gamma is None else {'gamma': gamma})
    return dataclasses.replace(train.CONFIG, **overrides), built
```

- `dataclasses.replace` makes a *copy* of the starter's `train.CONFIG` with some fields changed. This is the
  same mechanism the official baseline used for `eps_start`, so `starter/` is not touched.
- `gamma=None` (the default) adds nothing, so `cand5m_ddqn` would be rebuilt exactly as it ran.
- `--gamma 0.99` on the command line passes the value through.

## `tests/test_ddqn_gamma.py`

1. Builds both configs and lists every field where they differ. The list must be exactly `['gamma']`.
2. Checks that `gamma=None` gives the config that the official run *recorded* in its `summary.json`
   (device aside), so the default path really is the official baseline.

## `slurm/ddqn_g099.sbatch`

A copy of `cand5m_ddqn.sbatch`. Apart from comments it changes the job name, the output folder and the
command (`--experiment ddqn_g099 --gamma 0.99`). Everything else is identical: 24 h, 1 GPU, 4 CPUs, 3
seeds as an array, and snapshots every 250k.

## Smoke run

2,000 steps on the CPU: the recorded config shows γ 0.99, and all other values equal the official
baseline's. DDQN starts learning only after 5,000 transitions are in the buffer, so a 2k-step run checks
the plumbing (config, logs, checkpoint), not a γ-dependent update. The γ path itself is the starter's
unchanged Double DQN target, `r + (1 − done)·γ·Q_target(s', a*)`.

# Step 07: PQN pre-flight ("pqn_mario") and a smoke-model package for teammates

## Big picture

The group has not chosen a paper. PQN is the coach's recommendation for discussion. Step 07 does two
things that feed that discussion, and would be needed anyway if PQN is chosen.

**(a) Pre-flight: does the PQN configuration we would actually use reach DDQN-like behaviour on 1-1
within 1M env steps?**
- Step 06b showed two separate fixes, each helping:
  - more gradient steps per sample (v1, 8 epochs);
  - a slower ε schedule with a 0.05 floor (v3).
- "pqn_mario" combines them. Its LN on/off pair also re-runs the paper's central ablation in the
  config that matters.
- Criteria and a prediction were committed first (777f8da).

**(b) A package teammates can run without our repo.**
- Four smoke models.
- One `agent.py` that loads all of them through `starter/verify.py`.
- A README with numbers, checksums and the verify outputs.
- `submission/agent.py` is also the start of our final submission's interface.

## (a) Code changes

**`src/pqn.py`: `PQNConfig.eps_decay_steps` and `epsilon`.**
- Before, ε decayed over a *fraction* of the run (`eps_decay × total_steps`). That is what the PQN
  paper does, but it means a 10M run would explore 10× longer than a 1M run.
- The new field sets an absolute step count. 0 keeps the old behaviour, so every earlier config is
  unchanged.
- `epsilon` uses `cfg.eps_decay_steps or cfg.eps_decay * cfg.total_steps`; `or` falls back when the
  field is 0.

**`scripts/test_pqn.py`.** A hand-computed check of the absolute schedule:

| env steps | ε | why |
|---|---|---|
| 0 | 1.0 | start |
| 150 | 0.525 | halfway between 1.0 and 0.05 |
| 300 | 0.05 | the floor |
| 9,000 | 0.05 | stays flat |

`total_steps` = 10,000 is set to show it no longer matters.

**`scripts/train_pqn.py`: `MARIO` and `MARIO_GRID`.**
- `MARIO` holds the four overrides of Table 5.
- The grid is LN on/off × seeds 0 and 1 (indices 0–3), built with a comprehension so the four
  entries cannot drift apart.
- `--print-grid` shows the mapping.

**`slurm/pqn_mario.sbatch`.** A copy of `pqn_diag.sbatch` with:
- 4 tasks;
- `--grid mario`;
- 55 min: 2 × the slowest 8-epoch run we measured (606 steps/s, so 27.5 min per 1M).

## (b) `submission/agent.py`

The starter's `verify.py` does `import agent` and calls `agent.load_policy(path)`. Python looks for
`agent` first in the folder that holds `verify.py`, so whatever `agent.py` sits there is what gets
used. That is why teammates copy our `agent.py` (and the `pqn_net.py` it imports) next to `verify.py`.

- **`load_policy(path)`:**
  - loads the checkpoint dict;
  - builds the network with `build_pqn_net(state_dim, action_dim, use_layernorm)`;
  - loads the weights strictly (a missing or extra parameter raises, rather than silently playing
    with random weights);
  - returns a `GreedyQPolicy`.
- **One path for both kinds of checkpoint.**
  - PQN checkpoints store `use_layernorm`; the starter's `save_policy` does not.
  - With LayerNorm off, `build_pqn_net` builds exactly the starter's online branch, with the same
    parameter names (step 03a). So a DDQN checkpoint loads into it unchanged: `saved.get('use_layernorm', False)`.
  - This matters because our `agent.py` replaces the starter's in the teammate's folder. It must still
    play the DDQN models.
- **`GreedyQPolicy.act`.** The network was trained with the previous action as an input, one-hot,
  concatenated to the CNN features (starter `QBranch`). So the policy remembers its last action;
  `reset()` sets it back to 0 (NOOP), as the starter's `GreedyPolicy` does. The uint8 frames are
  scaled by 1/255 inside `QBranch.forward`, the same as in training.

**Checks.**
- Same Q-values as the original loaders on 64 random inputs: the starter's `load_agent` for DDQN,
  our `load_checkpoint` for PQN. max |ΔQ| = 0.0 for all four.
- Same game outcome as the starter's `agent.py` on the two DDQN models.
- `verify.py` run from a fresh copy of `starter/` with `PYTHONPATH` unset, exactly as the README tells
  teammates.

## The package: `share/smoke_models/`

- Only `README.md` is tracked in git (`.gitignore`: `share/**`, then `!share/**/README.md`). The
  models are 5.7 MB each and are reproducible from `runs/`.
- `agent.py` and `pqn_net.py` in the package are copies of `submission/agent.py` and `src/pqn_net.py`.
  The README gives their sha256, so a teammate can check that they have the same files.
- `smoke_models.zip` is the package as one file.

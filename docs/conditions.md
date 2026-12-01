# Conditions (step 09)

One row per experimental condition. The **condition id** is the name every script, table and figure
uses. The facts below were read from `runs/`, the `summary.json` configs, the Slurm logs and
`scripts/train_pqn.py` on 2026-12-01 at ~18:10 (Riyadh). The status column is updated when it changes.

| condition id | what it is | config name | runs/ path | seeds | status | saved checkpoint steps |
|---|---|---|---|---|---|---|
| `ddqn` | Baseline: the unchanged starter DDQN (`starter/train.py` train_agent, `train.CONFIG`, γ = 0.9) from scratch (INIT = None, ε_start = 1.0), 2-1 guard on, starter evaluation off | `scripts/ddqn_ref.py` + `slurm/cand5m_ddqn.sbatch` | `runs/cand5m_ddqn/<seed>/` | 0, 1, 2 | running, job 56840882 (2.73–2.89M of 5M at 18:05) | `step_0250000.pt` … `step_5000000.pt`, every 250,000 (20 files), + `final.pt` at the end |
| `pqn` | **Method**: PQN, `pqn_mario` config, LayerNorm after every conv and after the 512 layer, λ = 0.65, clipping 10 | `train_pqn.py --grid cand5m`, entries `ln_on` | `runs/cand5m_pqn/ln_on/<seed>/` | 0, 1, 2 | done, job 56840622 | `step_00250368.pt` … `step_05000192.pt`, every 250k rounded up to a whole rollout of 512 env steps (20 files), + `final.pt` (same weights as `step_05000192.pt`) |
| `pqn_noln` | **Ablation**: `pqn` with no LayerNorm anywhere (`use_layernorm=False`), nothing else changed | `--grid cand5m`, entries `ln_off` | `runs/cand5m_pqn/ln_off/<seed>/` | 0, 1, 2 | done, job 56840622 | as `pqn` |
| `pqn_lambda0` | **Variation 1**: `pqn` with λ = 0 (one-step targets), nothing else changed | `--grid var_lambda` (`VAR_LAMBDA_GRID`, entry `lam0`) | `runs/var_lambda/lam0/<seed>/` | 0, 1, 2 | running, job 56868178 (2.72–3.32M of 5M at 18:05) | as `pqn` (`step_00250368.pt` … so far) |
| `pqn_ln_dense` | **Variation 2**: LayerNorm only after the 512-unit dense layer (Eq. 5 of the paper) | `pqn_ln_dense` (Selim's placement switch, `placement="dense"`) | planned: `runs/var_lnplace/ln_dense/<seed>/` | 0, 1, 2 | to run (after Selim's PR; Omar step 11) | as `pqn` |
| `pqn_ln_conv` | **Variation 2, optional arm**: LayerNorm only after the conv layers | `pqn_ln_conv` (`placement="conv"`) | planned: `runs/var_lnplace/ln_conv/<seed>/` | 0, 1, 2 | to run, if time allows | as `pqn` |

Notes:
- **`pqn` serves three roles.** It is the method, the λ = 0.65 arm of variation 1, and the "LN
  everywhere" arm of variation 2's 2 × 2 design:

  | | no LN in the convs | LN in the convs |
  |---|---|---|
  | **no LN at the dense layer** | `pqn_noln` | `pqn_ln_conv` |
  | **LN at the dense layer** | `pqn_ln_dense` | `pqn` |

  No separate runs exist for these roles.
- **Shared settings.** All PQN conditions use the same budget (5M env steps summed over 16 envs),
  start at 1-1 and have the 2-1 guard on. They differ from `pqn` in exactly one setting.
  `ddqn` has the same budget with 1 env.
- **Checkpoint files.**
  - All checkpoints use the 8 `COURSE_MOVEMENT` actions; `['NOOP']` is index 0.
  - PQN checkpoints load with `submission/agent.py` `load_policy` (or `src/pqn.py`
    `load_checkpoint`). DDQN checkpoints load with `starter/agent.py` `load_policy`, or with ours,
    which gives identical Q-values (step 07).
  - A PQN `final.pt` holds exactly the weights of its `step_05000192.pt`. Only the archive names
    inside the file differ, so the bytes are not identical.
- **Seeds.** Seed s of one condition and seed s of another share the same RNG seed. This is how the
  pre-registered criteria pair them.
- **Variation 2 paths and arm names** are planned here. Step 11 creates them with exactly these
  names.

# Conditions (step 09)

One row per experimental condition. The **condition id** is the name every script, table and figure
uses. The facts below were read from `runs/`, the `summary.json` configs, the Slurm logs and
`scripts/train_pqn.py` on 2026-12-01 at ~18:10 (Riyadh). The status column is updated when it changes.

**Reported runs (Omar, 2026-12-02 13:00):** the Ibex runs listed below, from `main`. Runs made on branches
are replications (table at the end); their owners move them to `results/replication/` in their own PRs.

| condition id | what it is | config name | runs/ path | seeds | status | saved checkpoint steps |
|---|---|---|---|---|---|---|
| `ddqn` | Baseline: the unchanged starter DDQN (`starter/train.py` train_agent, `train.CONFIG`, γ = 0.9) from scratch (INIT = None, ε_start = 1.0), 2-1 guard on, starter evaluation off | `scripts/ddqn_ref.py` + `slurm/cand5m_ddqn.sbatch` | `runs/cand5m_ddqn/<seed>/` | 0, 1, 2 | done, job 56840882 (all 3 COMPLETED by 2026-12-01 23:10). Exported to `results/data/` (step 10b). | `step_0250000.pt` … `step_5000000.pt`, every 250,000 (20 files), + `final.pt` at the end |
| `ddqn_g099` | **Supplementary baseline** (§k): `ddqn` with γ = 0.99 only; descriptive, shown next to `ddqn`, never instead | `scripts/ddqn_ref.py --gamma 0.99` + `slurm/ddqn_g099.sbatch` | `runs/ddqn_g099/<seed>/` | 0, 1, 2 | submitted 2026-12-02 18:17, job 56941287 | as `ddqn` |
| `pqn` | **Method**: PQN, `pqn_mario` config, LayerNorm after every conv and after the 512 layer, λ = 0.65, clipping 10 | `train_pqn.py --grid cand5m`, entries `ln_on` | `runs/cand5m_pqn/ln_on/<seed>/` | 0, 1, 2 | done, job 56840622 | `step_00250368.pt` … `step_05000192.pt`, every 250k rounded up to a whole rollout of 512 env steps (20 files), + `final.pt` (same weights as `step_05000192.pt`) |
| `pqn_noln` | **Ablation**: `pqn` with no LayerNorm anywhere (`use_layernorm=False`), nothing else changed | `--grid cand5m`, entries `ln_off` | `runs/cand5m_pqn/ln_off/<seed>/` | 0, 1, 2 | done, job 56840622 | as `pqn` |
| `pqn_lambda0` | **Variation 1**: `pqn` with λ = 0 (one-step targets), nothing else changed | `--grid var_lambda` (`VAR_LAMBDA_GRID`, entry `lam0`) | `runs/var_lambda/lam0/<seed>/` | 0, 1, 2 | done, job 56868178 (all 3 COMPLETED by 2026-12-01 18:59). Exported to `results/data/` (step 10b). | as `pqn` |
| `pqn_ln_dense` | **Variation 2**: LayerNorm only after the 512-unit dense layer (Eq. 5 of the paper) | `pqn_ln_dense` (Selim's placement switch, `placement="dense"`; `--grid var_lnplace`, tasks 0–2) | `runs/var_lnplace/ln_dense/<seed>/` | 0, 1, 2 | code merged 71e661f (step 11); submitted 2026-12-02 16:15, Ibex job 56936209 (`slurm/var_lnplace.sbatch`) | as `pqn` |
| `pqn_ln_conv` | **Variation 2, optional arm**: LayerNorm only after the conv layers | `pqn_ln_conv` (`placement="conv"`; `--grid var_lnplace`, tasks 3–5) | `runs/var_lnplace/ln_conv/<seed>/` | 0, 1, 2 | code merged 71e661f (step 11); submitted 2026-12-02 16:15, Ibex job 56936209 (`slurm/var_lnplace.sbatch`) | as `pqn` |
| `pqn_lambda035` | **Experiment B**: `pqn` with λ = 0.35 | `pqn_lambda035` (`--grid lambda_sweep`, tasks 6–8) | `runs/var_lambda/lam035/<seed>/` | 0, 1, 2 | done, job 56893916 (tasks 6–8; Omar, §i fallback; array COMPLETED by 2026-12-02 03:45). Exported to `results/data/` (step 10b). | as `pqn` |
| `pqn_lambda050` | **Experiment B**: `pqn` with λ = 0.5 | `pqn_lambda050` (`--grid lambda_sweep`, tasks 9–11) | `runs/var_lambda/lam050/<seed>/` | 0, 1, 2 | done, job 56893916 (tasks 9–11; Omar, §i fallback; array COMPLETED by 2026-12-02 03:45). Exported to `results/data/` (step 10b). | as `pqn` |
| `pqn_lambda090` | **Experiment B**: `pqn` with λ = 0.9 | `pqn_lambda090` (`--grid lambda_sweep`, tasks 3–5) | `runs/var_lambda/lam090/<seed>/` | 0, 1, 2 | done, job 56893916 (tasks 3–5; Omar, §i fallback; array COMPLETED by 2026-12-02 03:45). Exported to `results/data/` (step 10b). | as `pqn` |
| `pqn_lambda100` | **Experiment B**: `pqn` with λ = 1 (32-step truncated return) | `pqn_lambda100` (`--grid lambda_sweep`, tasks 0–2) | `runs/var_lambda/lam100/<seed>/` | 0, 1, 2 | done, job 56893916 (tasks 0–2; Omar, §i fallback; array COMPLETED by 2026-12-02 03:45). Exported to `results/data/` (step 10b). | as `pqn` |
| `pqn_epochs2` | **Experiment C**: `pqn` with 2 update epochs (Table 5) | `pqn_epochs2` (`--grid var_epochs`, tasks 0–2) | `runs/var_epochs/e2/<seed>/` | 0, 1, 2 | done, job 56875247 (tasks 0–2 COMPLETED by 2026-12-01 20:45). Exported to `results/data/` (step 10b). | as `pqn` |
| `pqn_lambda_staged` | **Post hoc** (not pre-registered): `pqn` with λ scheduled during training: 1 → 0.65 linearly by 300k env steps, 0.65 to 4M, linearly to 0 by 4.5M, then 0 to 5M (λ is fixed within each rollout) | `--grid lambda_decay`, entry `staged` (tasks 0–2) | `runs/lambda_schedules/staged/<seed>/` (trained as `runs/lambda_decay/57140615/staged/<seed>/` on Muhammet's account) | 0, 1, 2 | done, Ibex array 57140615 (A100), commit 8b2ceaa; logs and summaries merged in step 16c | final.pt on Muhammet's account, not verified (no read access) |
| `pqn_epochs4` | **Experiment C**: `pqn` with 4 update epochs | `pqn_epochs4` (`--grid var_epochs`, tasks 3–5) | `runs/var_epochs/e4/<seed>/` | 0, 1, 2 | done, job 56875247 (tasks 3–5 COMPLETED by 2026-12-01 20:45). Exported to `results/data/` (step 10b). | as `pqn` |

Notes:
- **`pqn` serves four roles.** It is the method, the λ = 0.65 arm of variation 1 and Experiment B,
  the "LN everywhere" arm of variation 2's 2 × 2 design, and the E = 8 arm of Experiment C:

  | | no LN in the convs | LN in the convs |
  |---|---|---|
  | **no LN at the dense layer** | `pqn_noln` | `pqn_ln_conv` |
  | **LN at the dense layer** | `pqn_ln_dense` | `pqn` |

  No separate runs exist for these roles.
- **Config names** (step 09b) are keys of `CONFIGS` in `scripts/train_pqn.py`: `pqn_mario` (= `pqn`) and
  one entry per variation. `test_variation_configs` checks that each differs from `pqn_mario` in exactly one
  field. `pqn_ln_dense` and `pqn_ln_conv` are added with Selim's switch.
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
- **Variation 2 paths and arm names** are the ones step 11 uses (`--grid var_lnplace`).

## Replications (not the reported runs; step 10b)

These runs repeat reported conditions outside the official runs. They are listed so that nobody mistakes
them for the reported data. Their owners move them to `results/replication/` in their own PRs. Facts are
from each branch's `summary.json` files and from `sacct`, read on 2026-12-02 ~13:20.

| who | conditions | where | job / host | code commit recorded | branch (state on 2026-12-02 ~13:20) |
|---|---|---|---|---|---|
| Abdou | Experiment B: λ = 1, 0.9, 0.35, 0.5 × seeds 0–2 | GPU workstation KW61144 (V100, no Slurm) | host KW61144, started 2026-12-01 23:53, ended 2026-12-02 08:35 | 31ce258 (branch-only) | `abdou/lambda-sweep` (ffc526a): logs at `results/data/var_lambda/`, summaries at `runs/var_lambda/` |
| Selim | Variation 2: `pqn_ln_dense`, `pqn_ln_conv` × seeds 0–2 | GPU workstation KW61145 (no Slurm) | host KW61145 | 1caa441 (branch-only) | `selim/ln-placement` (cac85ea): logs at `results/data/var_lnplace/`, summaries at `runs/var_lnplace/` |
| Muhammet | Experiment B: λ = 1, 0.9, 0.35, 0.5 × seeds 0–2 | Ibex, Muhammet's account (annayem) | job 56891603 (array 0-11%6, all 12 COMPLETED 0:0, 2026-12-02 00:46–04:42; e.g. gpu210-18) | 560ede3 (`slurm/lambda_sweep.sbatch` commit) | `abdou/analysis` (0efdb4a): logs at `results/data/var_lambda/`, summaries at `runs/var_lambda/` |

Variation 2 official runs are on Ibex (step 11, `slurm/var_lnplace.sbatch`); Selim's KW61145 runs are a
replication.

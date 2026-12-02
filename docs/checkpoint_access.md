# Checkpoint access on Ibex (step 09c)

Muhammet (Ibex user `annayem`) evaluates checkpoints that live in Omar's Ibex folder. This page lists
exactly what he can read and the path of every checkpoint the held-out protocol needs
(`docs/preregistration.md` §d and §j). Condition ids are those in `docs/conditions.md`.

## How access works

- **The top folder.** `/ibex/user/abdaob0b` is private (`drwx------`). One POSIX ACL entry,
  `user:annayem:--x`, lets `annayem` pass *through* it, and nothing else:

  ```
  $ getfacl -p /ibex/user/abdaob0b
  user::rwx
  user:annayem:--x
  group::---
  mask::--x
  other::---
  ```

- **He cannot list the top folder.** `ls /ibex/user/abdaob0b` gives "Permission denied". Everything
  must be opened by its full path.
- **Inside the project.** The repo `/ibex/user/abdaob0b/cs224-mario` and its `runs/` are
  world-readable (`drwxr-xr-x`, `.pt` files `-rw-r--r--`). From there on he can list folders and
  read files normally.
- **What else he can read.** Only the `cs224-mario` working tree (code, docs, results, `runs/`,
  `.venv`), plus the uv cache in `/ibex/user/abdaob0b/.cache`.
- **What is private.** Everything else was made private on 2026-12-02: the backups, the old-history
  copies, the repo's `.git` and an older course folder. No other Ibex user has any access.
- **Granted:** 2026-12-02 (step 09c). To remove it: `setfacl -x u:annayem /ibex/user/abdaob0b`.

## Checkpoint paths

Prefix every path with `R=/ibex/user/abdaob0b/cs224-mario/runs`. Seeds are 0, 1, 2.

**PQN checkpoints** (every 250k env steps, rounded up to a whole 512-step rollout; 20 files per run):

```
step_00250368.pt step_00500224.pt step_00750080.pt step_01000448.pt step_01250304.pt
step_01500160.pt step_01750016.pt step_02000384.pt step_02250240.pt step_02500096.pt
step_02750464.pt step_03000320.pt step_03250176.pt step_03500032.pt step_03750400.pt
step_04000256.pt step_04250112.pt step_04500480.pt step_04750336.pt step_05000192.pt
```

Each run also has `final.pt`, with the same weights as `step_05000192.pt`.

**DDQN checkpoints** (every 250,000 env steps; 20 files per run):
`step_0250000.pt` … `step_5000000.pt` in steps of 250,000, plus `final.pt`.

| condition | §d / §j needs | path | status (2026-12-02 01:50) |
|---|---|---|---|
| `pqn` | every checkpoint | `$R/cand5m_pqn/ln_on/<seed>/checkpoints/step_*.pt` | present, 3 × 20 + final |
| `ddqn` | every checkpoint | `$R/cand5m_ddqn/<seed>/checkpoints/step_*.pt` | present, 3 × 20 + final |
| `pqn_noln` | final only | `$R/cand5m_pqn/ln_off/<seed>/checkpoints/final.pt` | present |
| `pqn_lambda0` | final only | `$R/var_lambda/lam0/<seed>/checkpoints/final.pt` | present |
| `pqn_lambda035` | final only | `$R/var_lambda/lam035/<seed>/checkpoints/final.pt` | running (job 56893916) |
| `pqn_lambda050` | final only | `$R/var_lambda/lam050/<seed>/checkpoints/final.pt` | pending (job 56893916, tasks 9–11) |
| `pqn_lambda090` | final only | `$R/var_lambda/lam090/<seed>/checkpoints/final.pt` | running (job 56893916) |
| `pqn_lambda100` | final only | `$R/var_lambda/lam100/<seed>/checkpoints/final.pt` | running (job 56893916) |
| `pqn_epochs2` | final only | `$R/var_epochs/e2/<seed>/checkpoints/final.pt` | present |
| `pqn_epochs4` | final only | `$R/var_epochs/e4/<seed>/checkpoints/final.pt` | present |
| `pqn_ln_dense` | final only | `$R/var_lnplace/ln_dense/<seed>/checkpoints/final.pt` | planned (step 11) |
| `pqn_ln_conv` | final only | `$R/var_lnplace/ln_conv/<seed>/checkpoints/final.pt` | planned (step 11) |

- **Size.** The `pqn` and `ddqn` step files total 682 MB (120 files); each final is about 5.7 MB.
  Read them in place; there is no need to copy them.
- **The submission checkpoint** (preregistration §a, seed 1):
  `/ibex/user/abdaob0b/cs224-mario/runs/cand5m_pqn/ln_on/1/checkpoints/final.pt`

## Muhammet's own check (muhammet-01)

From his own Ibex account, inside an allocation:

```
ls /ibex/user/abdaob0b                       # expected: Permission denied (cannot list the top folder)
ls /ibex/user/abdaob0b/cs224-mario/runs/     # expected: the experiment folders
ls -l /ibex/user/abdaob0b/cs224-mario/runs/cand5m_pqn/ln_on/1/checkpoints/final.pt
```

The blind rule still applies. Loading a checkpoint and running it on 1-1 is fine. No 2-1 number may
come from a trained checkpoint until Omar posts "submission fixed at <hash>".

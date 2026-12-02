# Step 10b: export the official Ibex runs

## Big picture

Teammates without Ibex (Ans, Abdou, Selim) can only analyse what is in git. `runs/` is git-ignored except
`summary.json`, so the training logs reach them through `scripts/export_data.py`. That script packs each
run's `episodes.csv` and `updates.csv` into `results/data/<same path>.csv.gz` (step 08b).

This step exports the runs that finished since step 08b:
- `ddqn`;
- `pqn_lambda0`;
- the four λ-sweep conditions;
- the two epoch conditions.

It does this *before* any branch is merged, so that the official Ibex data sits at the official paths
first. The replications on the branches then have to move to `results/replication/` rather than
overwrite them.

The step computes no S and no comparison. It moves files and checks that they are complete and
unchanged.

## 1. Completion check (read-only, not committed)

A short script read each run's `summary.json` and `updates.csv`. It checked that:
- the run reached its budget: 5,000,192 for PQN (whole rollouts of 512) and 5,000,000 for DDQN (1 env,
  stops exactly at the budget);
- `final.pt` exists;
- the run did not stop on a non-finite value (`stopped_nonfinite_at` is null);
- no logged number in `updates.csv` is NaN or inf.

`sacct` then confirmed exit code 0:0 for all 24 array tasks. The script lives in the session scratchpad,
because it was a one-off check, not part of the pipeline.

## 2. `scripts/export_data.py`

The one change is two names added to `EXPERIMENTS`: `var_lambda`, which covers `lam0` and the four sweep
folders, and `var_epochs`.

Two existing properties make re-running safe:
- **Only finished runs are exported.** The exporter walks `summary.json` files, and a run writes that
  file last.
- **Re-exporting is byte-stable.** `gzip` is called with `mtime=0`, so the same CSV always gives the same
  bytes. The 56 files exported in 08b came out identical, and `git status` shows them unchanged.

**Round-trip check.** Each new `.gz` was decompressed (`zcat`) and compared byte-for-byte (`cmp`) with
its source CSV in `runs/`: 0 mismatches.

## 3. `summary.json` in git

`.gitignore` has `runs/**`, then re-includes directories and `summary.json`, and ignores `*.pt`.
`git add -n` listed exactly 24 paths, all `summary.json`, and `git check-ignore` confirmed that `final.pt`
is ignored.

## 4. `docs/conditions.md`

- The status cells now say "done … Exported to `results/data/` (step 10b)".
- A new table lists the three replications: who, where, job or host, the recorded code commit, and the
  branch with its paths. The facts come from `git show <branch>:<path>/summary.json` and `sacct`, without
  checking anything out.

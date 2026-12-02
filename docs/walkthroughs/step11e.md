# Step 11e: PR comment correction and read-only checks

## Big picture

This step changes no code and starts no job. It corrects one review comment and runs checks whose answers
decide the next merge round and the final export (step 12):
- the palette state on main;
- test coverage;
- what the replication branches must move;
- whether Variation 2 finished;
- whether the γ = 0.99 DDQN is learning.

## 1. Comment correction

My 11d comment on Ans's #2/#3 asked for more than Omar did (also dropping the draft PDFs, which are on Ans's
file list). A follow-up on #2 restates the two real requests, and #3 gets a link to it, since #3 is stacked
on #2.

## 2. Palette

`git ls-tree origin/main scripts/palette.py` prints nothing: the file is not on main. Only Ans's unmerged PRs
have it. So main has no mismatch yet; the comparison happens when #2 comes back.

| report/palette.md | scripts/palette.py on origin/main |
|---|---|
| Ink #2E3440 (text) | absent (file not on main) |
| Slate #4C6A92 (headings, links) | absent |
| Sage #7FA38A (method, pqn) | absent |
| DustyRose #C48B8B (ablation, pqn_noln) | absent |
| WarmGrey #8C8C8C (baseline, ddqn) | absent |
| Ochre #C9A66B (λ sweep) | absent |
| Plum #8E7BA6 (LN placement) | absent |
| Teal #6A9FA0 (epochs) | absent |
| Sand #F5F1E8 (box backgrounds) | absent |

## 3. Tests

`git ls-tree -r origin/main` lists six test files. Five ran in 11d. `scripts/test_vec_env.py` did not; it ran
now, and every env it builds uses `make_env()`'s default start, 1-1.

## 4. Replication branches

`git diff --name-status main...origin/<branch>` lists a branch's own changes. Each path is then sorted into:
- **(a)** on the owner's list;
- **(b)** a run output at an official path (`runs/` or `results/` outside `results/replication/`);
- **(c)** anything else.

For (b), the destination is `results/replication/<owner>/` + the same path. For example,
`results/data/var_lambda/lam035/0/episodes.csv.gz` on Abdou's branch goes to
`results/replication/abdou/results/data/var_lambda/lam035/0/episodes.csv.gz`. Sizes come from
`git cat-file -s <ref>:<path>`, without checking anything out. `abdou/analysis` carries only Muhammet's
commits (his Ibex job 56891603), so it is classed under Muhammet.

| branch (owner) | (a) on list | (b) run outputs → results/replication/<owner>/… | (c) other outside the list |
|---|---|---|---|
| abdou/lambda-sweep (Abdou) | 0 | 38: results/analysis/lambda_sweep_{scores,verdicts}.csv, results/data/var_lambda/lam{035,050,090,100}/{0,1,2}/{episodes,updates}.csv.gz, runs/var_lambda/…/summary.json ×12 | PROJECT_LOG.md (M), docs/conditions.md (M), scripts/export_data.py (M), scripts/analyse_lambda_sweep.py, scripts/{run,finish}_lambda_workstation.sh, slurm/lambda_sweep.sbatch |
| abdou/analysis (Muhammet) | 0 | 36: results/data/var_lambda/lam{035,050,090,100}/{0,1,2}/{episodes,updates}.csv.gz, runs/var_lambda/…/summary.json ×12 | scripts/export_data.py (M), slurm/lambda_sweep.sbatch |
| selim/ln-placement (Selim) | 8 (code already on main via step 11; selim-01.md not yet) | 20: results/analysis/ln_placement_{scores,verdicts}.csv, results/data/var_lnplace/ln_{dense,conv}/{0,1,2}/{episodes,updates}.csv.gz, runs/var_lnplace/…/summary.json ×6 | scripts/export_data.py (M), scripts/test_pqn.py (M) |

Sizes: every file is ≤ 622,000 bytes. The branch totals are 9.35 MB, 9.22 MB and 4.62 MB. No .pt or .npz.

## 5. var_lnplace

Each run's `summary.json` gives the env steps, the non-finite stop, guard events and the commit read at
start, and `checkpoints/final.pt` exists. `sacct -X` gives one line per array task.

## 6. ddqn_g099 health without a loss log

The starter's `train_agent` prints only at evaluation time, and evaluation is off, so the Slurm logs hold just
the START line and the GPU name. There is no update counter or loss to read. Learning is shown instead by:
- `episodes.csv` growing;
- the 250k snapshot. Rebuilding the initial network with the same seed on the CPU (seed, then `DDQNAgent`,
  in the same order as `ddqn_ref.py`) gives weights that differ in all 10 tensors from the snapshot. Its
  Q-values are in the hundreds, as returns with γ = 0.99 should be, while an untrained net gives ≈ 0. All
  values are finite.

DDQN learns from step 5,000 at one update per step. By 250k it has done ~245k updates.

## 7. Ans's questions

The question section is only in the newest version of `docs/status/ans-changes.md`, on `ans/claims`.

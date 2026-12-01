# Step 08b: making the repo usable by the whole group

## Big picture

Until now, the repo lived only on Ibex (`/ibex/user/...`, which is not backed up), and only Omar
could run or read anything. This step makes three things possible for teammates:

1. **Get the code.** A GitHub remote. Adding it is done; the push waits for an SSH key.
2. **Get the data without Ibex.** The training logs, compressed, are tracked in git. A teammate can
   re-run every analysis and make every figure from a clone.
3. **Know how to work.**
   - `README.md` says what the project is and how to set it up and run it.
   - `docs/TEAM.md` says how we use Ibex, and how someone without Ibex contributes.

No experiment was run and no result changed.

## `scripts/export_data.py`

- **Why.** `runs/` is git-ignored except each run's `summary.json`. That was the right choice: runs
  hold checkpoints of 5.7 MB each, saved every 250k steps. But every analysis script reads
  `runs/<exp>/.../updates.csv` and `episodes.csv`. So we copy only those two files per run into git.
- **Where.** `results/data/` mirrors the path under `runs/`, for example
  `runs/cand5m_pqn/ln_on/0/updates.csv` → `results/data/cand5m_pqn/ln_on/0/updates.csv.gz`.
  Because the path is the same, unpacking is a path swap, and the analysis scripts need no change.
- **`export()`.**
  - Walks each listed experiment and exports only runs that have a `summary.json`. Training writes
    that file last, so a run still going (cand5m_ddqn today) is skipped rather than half-copied.
  - gzip with `mtime=0`. A normal gzip header stores the time of compression, so re-exporting an
    unchanged CSV would give different bytes and a pointless git change. With mtime fixed, the same
    CSV always gives the same file. This was checked: two exports have identical sha256 sums.
- **`unpack()`.**
  - The reverse, for a fresh clone.
  - It never overwrites, because on Ibex `runs/` holds the originals.
- **Size.** CSV compresses about 3.5× (28 MB → 7.7 MiB). The DDQN logs will add well under 1 MB (episodes.csv only; ddqn_ref is about 110 KB raw per 1M steps).

## `README.md`

This is a draft for the group to edit. In order:
- what PQN is, in one sentence, and the three final roles (baseline, method, ablation);
- the 2-1 rule;
- the repository layout;
- setup: the starter's commands, with the wheel folder at `starter/wheels`, plus matplotlib, and the
  lock file;
- tests;
- training, on Slurm and by hand;
- analysis;
- `verify.py`;
- where results live.

Every command in it was run in this step or in an earlier one.

## `docs/TEAM.md`

- The rules that apply to everyone (starter read-only, no 2-1 tuning, pre-registration, no
  checkpoints in git).
- Seven Ibex lessons, each one something that went wrong or nearly did:
  - Claude Code killed on a login node, and the `claude()` guard in `~/.bashrc`;
  - `srun --jobid … --overlap` to get back into an allocation;
  - sbatch for long work, with a measured walltime margin;
  - the observed CPUs-per-GPU caps;
  - asking before big jobs;
  - never cancelling a running job;
  - exporting logs after runs.
- How a member without Ibex works:
  - clone, set up the environment, run the CPU tests;
  - unpack the logs and run the analysis;
  - push a branch and open a pull request;
  - an Ibex member submits any runs.

## How it was checked

A fresh `git clone` of the commit, in a scratch folder, with the same Python environment:
- the unpack recreated all 56 CSVs;
- `analyse_cand5m.py` produced a `cand5m.md` byte-identical to the Ibex one;
- the other three analysis scripts exited 0, with the greedy columns empty because there are no
  checkpoints;
- both test files passed (`VEC_ENV_TESTS_OK`, `PQN_TESTS_OK`, about 30 s each).

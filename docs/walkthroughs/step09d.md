# Step 09d: Experiment B from Omar's account

## Big picture

- Experiment B (the λ sweep, `docs/preregistration.md` §f) was planned to run from Abdou's Ibex account.
- Abdou has no Ibex access, so the fallback that §i wrote down in advance applies: Omar runs B.
- Nothing about *what* is tested changes: same configs, same seeds, same criteria. Only the account
  and the paths change; the paths are now in this repo.
- Because the fallback was fixed before any B result existed, using it is not a choice made after
  seeing data.

## Files

- **`slurm/var_lambda_sweep.sbatch`.** A copy of `var_epochs.sbatch` (step 09b). Outside the
  comments, exactly four things change:
  - the job name;
  - `--array=0-11%12` (12 tasks, all allowed at once);
  - `--output` (Slurm logs in `runs/var_lambda/`);
  - the training command (`--grid lambda_sweep --experiment var_lambda`).

  The resources (1 GPU, 12 CPUs, 64 GB, 3 h, A100 or V100) are identical.
  - **Why a new name.** `slurm/var_lambda.sbatch` already exists. It is the script that produced the
    λ = 0 runs in step 08c, and `docs/conditions.md` and the 08c walkthrough point to it. Overwriting
    it would leave those runs pointing at a script that never ran them.
- **Task order.** The order comes from `LAMBDA_SWEEP_GRID` (step 09b): tasks 0–2 are λ = 1, 3–5
  λ = 0.9, 6–8 λ = 0.35 and 9–11 λ = 0.5. That is the §i priority. Slurm starts array tasks in index
  order, so if the queue is slow, the most important runs start first.
- **The `%12` throttle.** It comes from the per-user limits (24 GPUs, 1,300 CPUs). At submission
  nothing else of Omar's held a GPU, and 12 tasks need 12 GPUs and 144 CPUs.
- **`docs/conditions.md`.** The B rows now say run by Omar (§i fallback), with paths in this repo and
  job 56893916. The DDQN and Experiment C rows are marked done.
- **`PROJECT_LOG.md`.** The dated line about the fallback, plus the submission record.

## Checks before submitting (Omar's three)

1. The non-comment diff against `var_epochs.sbatch` shows only the four lines above.
2. No modified tracked files, and HEAD = origin/main. This matters because a pending task imports
   the code in this tree when it *starts*. `git_commit` is read at that moment (step 09), and
   Experiment C's summaries confirm it: they recorded cdf534f, matching their `START` lines.
3. The end time. The 3 h limit bounds every task, so any task that starts by 05:00 ends before
   Wed 08:00.

After submitting, the job id was recorded and committed in the same command, so a task that starts
meanwhile never sees a modified tree.

STATUS REPORT — step09d
Goal of this step:
  Run Experiment B (λ sweep) from Omar's account under the §i fallback (Abdou has no Ibex access), with the
  pre-registration unchanged.

What I built:
  slurm/var_lambda_sweep.sbatch  copy of var_epochs.sbatch: job name, --array=0-11%12, --output runs/var_lambda/,
                                 --grid lambda_sweep --experiment var_lambda (12 tasks in §i order)
                                 (new name: slurm/var_lambda.sbatch is the step-08c λ = 0 script, kept as run)
  docs/conditions.md             B rows: run by Omar (§i fallback), paths in this repo, job 56893916;
                                 ddqn and epochs rows: done
  PROJECT_LOG.md                 dated fallback line; submission record
  docs/walkthroughs/step09d.md

How I verified it:
  sacct 56840882 -> 3/3 COMPLETED (by 2026-12-01 23:10); 56875247 -> 6/6 COMPLETED (by 20:45)
  squeue at 01:36 -> only the bash allocation (8 CPUs, 0 GPUs) running; limits 24 GPUs / 1300 CPUs -> %12 fits
  --print-grid lambda_sweep -> 0-2 lam100, 3-5 lam090, 6-8 lam035, 9-11 lam050 (seeds 0,1,2)
  diff (non-comment lines) var_epochs -> var_lambda_sweep: only job-name, array, output, grid/experiment
  git status --untracked-files=no -> 0 lines; HEAD 12d0e5b == origin/main (before sbatch)
  git_commit recorded at start: src/pqn.py l.238; var_epochs/e2/0 summary = cdf534f = its START line
  docs/preregistration.md unchanged (cmp with origin/main; git diff 26c1fcc..HEAD empty)
  sbatch -> 56893916 at 01:38:43, array 0-11%12, PENDING (Priority); job id committed + pushed (18d85d7)
  git diff --stat 0caf77d -- starter/ -> empty

Results / measurements:
  Experiment B: 12 tasks x (1 GPU, 12 CPUs), <= 3 h each, <= 36 GPU-h.
  Estimated end if all start promptly: ~03:00-03:20 (8-epoch runs measured 1.3-1.6 h); worst ~04:00 (2.29 h);
  any task starting by 05:00 ends before Wed 08:00 (3 h limit).

Expected vs. observed (verdicts):
  No results; predictions are in §f (no λ beats 0.65; 0.65 beats λ = 0 and λ = 1).

Surprises / risks:
  - The array was PENDING (Priority) at submission; if the queue is slow, §i order decides what starts first.
  - Untracked run folders (runs/cand5m_ddqn, var_epochs, var_lambda) hold finished summaries; exporting them
    is a later step (export_data.py + commit of summary.json).

Questions for Omar:
  None.

Suggested next step: export the finished DDQN / Experiment C / λ = 0 logs (step 12 export), then analyse.
Walkthrough:             docs/walkthroughs/step09d.md

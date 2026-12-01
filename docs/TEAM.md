# Working on this repo as a team

Two kinds of members: those with an Ibex account, who run experiments, and those without, who
work on code, analysis and the report. Both work in the same GitHub repo
(`git@github.com:Drob99/pqn-mario.git`). The full Ibex notes, with sources, are in `docs/ibex_notes.md`;
this page is the short version of what we learned the hard way.

## Rules for everyone

- `starter/` is read-only. It defines the baseline and the grader.
- Never tune or choose anything on level 2-1 (the held-out level). `verify.py` plays into 2-1 for a
  model that clears 1-4, so its results are reported once at the end, never used to pick settings.
- Before an experiment, write the prediction and what would count against it in `PROJECT_LOG.md`,
  and commit it **before** the run starts.
- Same env-step budget for every condition; the DDQN baseline is trained from scratch.
- Checkpoints (`*.pt`) never go into git. Logs go in via `scripts/export_data.py` (results/data/).

## Ibex members

**1. Never run Claude Code (or anything heavy) on a login node.** Login nodes are for editing,
submitting and monitoring. Claude Code was killed twice on `login510-27`. Get a compute node first:

```sh
ssh <user>@glogin.ibex.kaust.edu.sa
tmux new -s mario                       # survives a dropped ssh; reattach: tmux attach -t mario
srun --pty --time=3-00:00:00 --cpus-per-task=8 --mem=32G bash -l    # a long CPU allocation
cd /ibex/user/$USER/cs224-mario && claude
```

A small guard in `~/.bashrc` makes this automatic: `claude` refuses to start when `hostname` is `login*`.

```sh
claude() {
  case "$(hostname)" in
    login*) echo "On a login node: run  srun --jobid=<alloc id> --overlap --pty bash -l  first"; return 1 ;;
  esac
  command claude "$@"
}
```

**2. Get back into an allocation you already have with `--overlap`.** A second shell on the same
node (after an ssh drop, or for a second window) is a new step inside the running job:

```sh
squeue -u $USER                                   # find the allocation's job id
srun --jobid=<id> --overlap --pty bash -l         # a shell on that node, sharing its CPUs
```

A tmux session lives on one login node; if ssh lands you on a different one, ssh to the one you
noted with `hostname`.

**3. Short checks run in the allocation; everything long goes through `sbatch`.** Tests, plots and
a few thousand env steps are fine on the CPU allocation. Training, benchmarks and anything over
~30 minutes go in `slurm/*.sbatch`; seeds and conditions are array tasks. A compute node can submit
GPU jobs. Size the job from a measured speed with ≥ 1.5–2× walltime margin (nodes are shared; we
saw ~40% slowdowns). The `--output` path in each sbatch file puts the `.out` log under `runs/<exp>/`.

**4. GPU limits we hit** (observed, not in the docs): at most 16 CPUs per A100 and 6 per V100;
`--constraint=a100|v100` accepts either. The emulator is CPU-bound, so CPUs matter as much as GPUs.

**5. Ask before submitting** any job over 1 GPU-hour or any job array, and record the job id in
`PROJECT_LOG.md`.

**6. Never `scancel` a job that `squeue` shows as running (`R`)** without asking the person who owns
the experiment. A pending (`PD`) job can be cancelled and resubmitted if a setting is wrong
(e.g. walltime); log it.

**7. After runs finish:** `python scripts/export_data.py`, commit `results/data/` and the runs'
`summary.json`, push.

## Members without Ibex

```sh
git clone git@github.com:Drob99/pqn-mario.git && cd pqn-mario
# environment: README.md "Environment setup" (CPU torch is fine)
source scripts/env.sh
python scripts/test_vec_env.py && python scripts/test_pqn.py     # CPU tests, a few minutes
python scripts/export_data.py --unpack                           # logs -> runs/
python scripts/analyse_cand5m.py                                 # analysis works from the logs alone
```

- Work on a branch, never directly on `main`: `git switch -c <name>/<topic>`, commit, `git push -u
  origin <name>/<topic>`, and open a pull request.
- A change that needs a run: put the config (a grid entry in `scripts/train_pqn.py` and an sbatch file)
  and the pre-registered prediction in the branch. An Ibex member reviews it, merges, submits, and
  exports the logs when the run finishes.
- Without checkpoints, the analysis scripts leave the "greedy" columns empty; don't commit
  regenerated `results/smoke/` files over the Ibex versions. Write new outputs under new names.
- The models themselves (`*.pt`) are shared outside git: `share/smoke_models.zip` on Ibex, sent on
  request.

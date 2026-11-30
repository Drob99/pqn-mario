# Ibex notes for the CS224 Mario project

Read on 2026-11-30 from the official KAUST Supercomputing Lab docs. Each fact links to its source
page. Anything **not** from the docs is marked **[not in docs]** and explained.

Short names for the source pages used below:

| Tag | URL |
|---|---|
| [QS] | https://docs.hpc.kaust.edu.sa/quickstart/ibex.html |
| [LOGIN] | https://docs.hpc.kaust.edu.sa/systems/ibex/login_node.html |
| [FS] | https://docs.hpc.kaust.edu.sa/systems/ibex/filesystem.html |
| [FAQ] | https://docs.hpc.kaust.edu.sa/systems/ibex/faqs.html |
| [POLICY] | https://docs.hpc.kaust.edu.sa/policy/ibex.html |
| [DISCOVER] | https://docs.hpc.kaust.edu.sa/data_management/discover_ibex_filesystems.html |
| [INTER] | https://docs.hpc.kaust.edu.sa/soft_env/job_schd/slurm/interactive_jobs/index.html |
| [JUPYTER] | https://docs.hpc.kaust.edu.sa/soft_env/job_schd/slurm/interactive_jobs/jupyter.html |
| [CMDS] | https://docs.hpc.kaust.edu.sa/soft_env/job_schd/slurm/commands.html |
| [ARRAY] | https://docs.hpc.kaust.edu.sa/soft_env/job_schd/slurm/jobarray.html |
| [CPU] | https://docs.hpc.kaust.edu.sa/soft_env/job_schd/slurm/ibex_cpu_jobs.html |
| [GPU] | https://docs.hpc.kaust.edu.sa/soft_env/job_schd/slurm/ibex_gpu_jobs.html |
| [T101] | https://docs.hpc.kaust.edu.sa/training/ibex_101_essentials.html |

## 1. Login nodes: glogin vs ilogin

- Submit **CPU-only** jobs from `ilogin`: `ssh -X username@ilogin.ibex.kaust.edu.sa` [LOGIN], [QS].
- Submit **GPU** jobs from `glogin`: `ssh -X username@glogin.ibex.kaust.edu.sa` [LOGIN], [QS], and
  "GPU jobs should be submitted from glogin node" [T101].
- A third login node, `vscode.ibex.kaust.edu.sa`, is for editing in an IDE like VS Code. It is still a
  shared resource, not a place to debug or run code [LOGIN].
- Login nodes are for editing job scripts, submitting and monitoring jobs, analysing results and moving
  data. They are "NOT appropriate for running computational jobs" [LOGIN].
- Off campus you need the KAUST VPN [POLICY].
- Ibex uses SLURM. Nodes are shared, so every job must request cores/CPUs, memory and wall time [QS].
  Wall time must be given for every job, interactive or batch, and the maximum is 14 days [POLICY].

## 2. Interactive allocations

The interactive-jobs page says to use `salloc` and `srun` [INTER].

**CPU only** (example from [DISCOVER]; run it from `ilogin`):
```sh
srun --pty --time=10:00 --mem=8G --nodes=1 --ntasks-per-node=1 bash -l
```
- Add `--cpus-per-task=N` to get N cores. This is the standard Slurm flag used in the CPU job examples
  [CPU]. The Mario emulator is CPU-bound, so we will want several cores.
- If `--mem` is not given, the default is 2 GB per CPU requested [CPU].
- The FAQ shows choosing a CPU architecture with `--constraint=intel` or `--constraint=amd` [FAQ].
- `exit` ends the session and frees the allocation [DISCOVER].

**GPU** (examples from [FAQ]; run them from `glogin`):
```sh
srun --pty --time=1:00 --gres=gpu:1 bash -l          # 1 GPU of any kind
srun --pty --time=1:00 --gres=gpu:p100:2 bash -l     # 2 GPUs of a specific model
```
- Batch scripts use `--gpus=1`, and can add `--constraint=v100` to pick a GPU type. Without it, Slurm
  gives "the oldest available GPU" [GPU].
- The Jupyter-on-Ibex example asks for `--gpus-per-node=v100:1 --cpus-per-gpu=6 --mem=32G
  --partition=batch` [JUPYTER].
- `ginfo` shows which GPU models are free. `ginfo --cpu 20 --gpu 2 --mem 512 a100` filters nodes
  [CMDS].
- GPU types on Ibex are A100, V100, P100, P6000, GTX 1080 Ti and RTX 2080 Ti [FAQ].

**How many CPUs fit next to a GPU** (added in step01; source:
https://docs.hpc.kaust.edu.sa/systems/ibex/compute_node.html). The number in brackets is how many
cores Slurm can allocate. Two cores per node run the WekaIO filesystem.

| GPU nodes | GPUs/node | Host CPU | Cores/node (allocatable) | `--constraint` |
|---|---|---|---|---|
| P100, GTX-1080Ti (Haswell) | 4 | Intel Haswell | 36 (34) | `p100`, `gtx1080ti` |
| GTX-1080Ti, RTX-2080Ti | 8 | Intel Skylake | 32 (30) | `gtx1080ti`, `rtx2080ti` |
| V100 | 4 | Intel Skylake | 32 (30) | `v100` |
| V100 | 8 | Intel Cascade Lake | 48 (46) | `v100`, `gpu_ai` |
| A100 | 4 | AMD Milan | 64 (62) | `a100`, `4gpus` |
| A100 | 8 | AMD Milan | 128 (126) | `a100`, `8gpus` |

So a 1-GPU job asking for 32 CPUs fits only on a V100 8-GPU node, an A100 node or a Haswell node.
It also takes most of a node's cores while using only one of its GPUs.

**CPUs per GPU: a proportional share of the node.** The compute-node page
(https://docs.hpc.kaust.edu.sa/systems/ibex/compute_node.html) gives, per node, the allocatable
cores and the number of GPUs. A100 nodes have 4 GPUs and 62 usable cores; V100 8-GPU nodes have 8
GPUs and 46 usable cores (table above). Dividing them gives each GPU's share of the node's CPUs:
A100 62 / 4 = 15.5, V100 46 / 8 = 5.75. The scheduler enforces caps that match these shares. The
page itself does not state a per-GPU rule; the "share" reading is our inference from its numbers.

The caps themselves are **[observed, not in docs]** (2026-11-30). The scheduler checks them at
submission. Example refusal:
`srun: error: The requested CPU count (16) exceeds the hard limit of 12 CPUs per GPU for V100 GPUs.`
`srun: error: Please update your code to ensure that the requested number of CPUs per GPU is 6 or less.`
Probes with `sbatch --test-only --gpus=1 --constraint=<gpu> --cpus-per-task=<c>` (which create no job):

| GPU | per-GPU share from the docs | observed cap |
|---|---|---|
| a100 | 62 / 4 = 15.5 | 16 accepted, 32 refused ("limit of 16 CPUs per GPU") |
| v100 | 46 / 8 = 5.75 (4-GPU nodes: 30 / 4 = 7.5) | 6 accepted; 12 gets a "limit of 6" message; 16 refused ("hard limit of 12") |
| gtx1080ti, p100 | 34 / 4 = 8.5 (Haswell nodes) | 32 accepted, so no cap seen |

The V100 hard limit of 12 and the missing cap on the old GPUs are not explained by the share rule.

Consequences:
- 1 A100 gets at most 16 CPUs. More CPUs means asking for more GPUs.
- On V100, use 6 CPUs per GPU or fewer.

**[observed, not in docs] Start-time estimates (2026-11-30, ~17:25).** Every `sbatch --test-only`
reported a start about 40 h ahead, around 2026-12-02 08:44 to 11:29. That included GPU types that
`ginfo` showed idle (3 A100, 12 V100, 24 GTX 1080 Ti) and even a plain 16-CPU job on `batch`.
`scontrol show reservation` showed only one unrelated single-node reservation. Treat these estimates
as the scheduler's worst case, not a forecast. We submit with `sbatch` instead of waiting
interactively. Job 56770543 (step01 benchmark) was submitted at 17:29:04 and showed `PD (Priority)`.

**Jupyter.** Submit a Jupyter server as an sbatch job. Its output file prints an `ssh -L ...
glogin.ibex.kaust.edu.sa` tunnel command, and you then open the printed URL in your laptop browser.
Shut it down from the Jupyter File menu, or the job keeps running until you `scancel` it [JUPYTER].
We don't plan to use Jupyter in this project.

## 3. Running Claude Code inside tmux

**[not in docs]** The KSL docs say nothing about tmux on Ibex. The only page that mentions it is the
Shaheen III application catalogue (https://docs.hpc.kaust.edu.sa/apps_catalogue/shaheen3.html).
So this section is ordinary tmux usage, not KSL guidance. I checked that `tmux 3.2a` is installed at
`/usr/bin/tmux` on compute node cn504-24 (output of `tmux -V`).

The pattern we are using right now:
```sh
ssh username@glogin.ibex.kaust.edu.sa     # or ilogin for CPU-only work
hostname                                  # note which login node you landed on
tmux new -s mario                         # tmux keeps the session alive if ssh drops
srun --pty --time=03:00:00 --cpus-per-task=8 --mem=32G bash -l   # get a compute node first
cd /ibex/user/$USER/cs224-mario && claude # Claude Code runs on the compute node, not the login node
```
- Detach with `Ctrl-b d`. Reattach with `tmux attach -t mario`.
- **[not in docs]** A tmux session lives on one particular login node. If `ssh glogin...` puts you on a
  different login node later, `ssh` to the one you noted (it showed up as `login510-27` in
  `scontrol show job` for this session's job).
- When the `srun` wall time ends, the shell, and Claude Code with it, is killed. Ask for enough time.
  The current session's job 56766110 has `TimeLimit=03:00:00`, 8 CPUs and 32 GB.

**Current setup (from 2026-11-30 21:55) [observed, not in docs].** Claude Code was killed twice
while running on login node `login510-27`, so it now runs inside a 3-day CPU allocation:
- **Job 56786990**: partition `batch`, node `cn509-07-l`, 8 CPUs, 32 GB, `TimeLimit=3-00:00:00`.
  It started 2026-11-30T21:55:08 and **ends 2026-12-03T21:55:25** (`scontrol show job 56786990`).
- Short checks and CPU-only work (tests, `cost_model.py`, plots) run directly on this node.
- GPU work, and anything longer than about 30 minutes, goes through `sbatch`, submitted from this
  node. A compute node can submit GPU jobs: `sbatch --test-only slurm/bench_step02.sbatch` run on
  `cn509-07-l` was accepted for partition `gpu` (estimated start 2026-12-02 12:09; earlier estimates
  were pessimistic, see §2).
- A few hours before the end time, write a handoff file in `docs/status/` (as for step 02a).

## 4. Batch jobs and job arrays

**Submit:** `sbatch my-jobscript.slurm` prints `Submitted batch job <id>`. The job is pending (`PD`)
until resources are free [CMDS].

A minimal GPU script, with the flags taken from [GPU] and [CPU]:
```sh
#!/bin/bash
#SBATCH --time=00:10:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
```
Note: the quickstart GPU example uses `#SBATCH --memory=100G` [QS]. The other pages use `--mem=`
[GPU], [CPU], and `--mem` is the real Slurm flag, so we will use `--mem`.

**Monitor:**
- `squeue -u $USER`, `squeue -j <jobid>`, `squeue -n <jobname>` [CMDS].
- `scontrol show job <jobid>` shows the full request and allocation [CMDS].
- `sacct -j <jobid>` shows accounting after the job ends [CMDS].
- `sacct --user=$USER --format=JobID,JobName,Partition,State,ExitCode` [T101].
- `sacct -j <job-id> -o MaxRSSNode` shows how much memory the job really used [CPU].

**Cancel:** `scancel <jobid>` cancels a job in any state [CMDS].

**Job arrays** (we will use these for seeds) [ARRAY]:
- `#SBATCH --array=N-M[:S]`. Each task gets `SLURM_ARRAY_TASK_ID`. `SLURM_ARRAY_JOB_ID` is the
  array's job id.
- `--array=0-50%5` runs at most 5 tasks at the same time. `--array=2,34,5` runs only the listed IDs.
- Use `$SLURM_ARRAY_TASK_ID` directly as the seed, or to pick a line from a parameter file.

**Limits** [POLICY]:
- At most 2000 running jobs (array tasks count too), 1300 CPU cores, 24 GPUs and 16 TB of memory at
  the same time.
- `batch` is the default partition.
- Fair share: the more you use, the lower the priority of your next jobs.
- Users without a PI are limited to 1 GPU, 20 CPUs and 2 days. Check with `whoismypi` [FAQ]. Output
  here: `You in the team of PI filippm`, so the standard limits apply.
- Shorter `--time` requests schedule sooner, through backfill [FAQ].

## 5. Where to keep what

| Location | Use | Size / notes | Source |
|---|---|---|---|
| `/home/$USER` | config/rc files, install scripts, important small files | 200 GB hard quota, backed up, NFS and slow. Don't run jobs from here, and don't put conda envs or caches here. Admins kill jobs that run on /home. | [FS], [POLICY] |
| `/ibex/user/$USER` | **code, venv, runs, checkpoints**: job input and output | 1.5 TB per user, fast WekaIO, kept for the account's lifetime, no quota extensions, **not stated to be backed up** | [FS], [POLICY] |
| `/ibex/tmp/$USER` | temporary overflow | purged after 60 days, no exceptions | [FS] |
| `/tmp`, `/local/scratch` on a compute node | per-job temporary files | deleted when the job ends | [POLICY], [DISCOVER] |

Decision: the repo, `.venv`, `runs/` and checkpoints live in `/ibex/user/abdaob0b/cs224-mario`. The docs
recommend `/ibex/user` for job data and checkpoints and warn against environments in `/home` [FS].
Because `/ibex/user` is not described as backed up, the git history should also be pushed to a remote.

## 6. Checking our usage

- Home quota: `quota -s` [FS], [FAQ]. The FAQ warns that it "might print a different username than
  yours". That happened here (it printed `congz`), and the numbers are still ours: 7.3 GB of 200 GB.
- `/ibex/user` quota: `df -h /ibex/user/$USER` [FS], [FAQ]. Here: 6.7 GB used of 1.5 TB.
- Past jobs and their resources: `sacct --user=$USER --format=JobID,JobName,Partition,State,ExitCode`
  [T101], and `sacct -j <id> -o MaxRSSNode` [CPU].
- Free GPUs right now: `ginfo` [CMDS].
- PI association, which decides the resource limits: `whoismypi` [FAQ].
- **[not in docs]** The docs do not describe a core-hour balance for Ibex. `sb` is documented only for
  Shaheen III [CMDS]. Ibex uses fair share instead of a charged allocation [POLICY].

**[observed] Actual queue wait, job 56770543** (1 A100, 16 CPUs, 64 GB, 15 min): submitted
17:29:04, started 17:43:14 (`sacct`), so the wait was **14 min 10 s**. The `--test-only` estimate
for the same request was "2026-12-02 09:23", about 40 h out.

**[observed, not in docs] DCGM job reports.** After a GPU job, Ibex writes
`<submit dir>/dcgm/<job name>/<job id>/dcgm-gpu-stats-<node>-<job id>.out`. It contains
execution time, energy, power, "Max GPU Memory Used", and SM and memory utilisation. For job
56770543 it reported 0 bytes max memory and 0% SM utilisation, although the CUDA check allocated
277 MB and ran matmuls, probably because the sampling missed a ~2 s GPU burst. Don't use it for peak
memory of short jobs; use `torch.cuda.max_memory_allocated()` and `nvidia-smi`. `dcgm/` is git-ignored.

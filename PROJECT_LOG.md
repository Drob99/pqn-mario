# PROJECT_LOG

Running log of decisions and results. One entry per step, newest at the bottom.

---

## step00 — repository, environment and starter checks (2026-11-30)

**Goal.** Set up the repo on Ibex, install the pinned environment, and confirm that the unchanged
starter code runs and that `pretrained.pt` clears at least 2 stages.

**Decisions.**
- The repo lives in `/ibex/user/abdaob0b/cs224-mario`. The KSL docs recommend `/ibex/user` for job
  input/output and checkpoints, and say not to put environments in `/home` (see `docs/ibex_notes.md` §5).
  `/ibex/user` is not described as backed up, so the repo should also be pushed to a remote (open
  question for Omar).
- `starter/` is an exact copy of the zip's `final_project/`. All 10 files match by sha256. Everything
  we write goes in `src/` and `scripts/` and imports from `starter/`.
- The `.venv` is at the repo root. It uses Python 3.13.18 from `uv venv --python 3.13` and the
  README's two install commands, with `--find-links starter/wheels`. `requirements.lock.txt` records
  the exact resolved versions (38 packages).
- `.gitignore` ignores `.venv/`, `runs/**` except `summary.json` and `summary.csv`, and `*.pt` except
  `starter/pretrained.pt`. It also ignores the course zip, which is redundant with `starter/`.

**Expected.** All three README checks pass. `verify.py pretrained.pt` reports `STAGES CLEARED >= 2`,
because the README says the checkpoint clears 1-1 and 1-2. A result of 0 or 1 would mean the
environment differs from the course's, for example the wrong nes-py build.

**Observed** (CPU-only node cn504-24, Slurm job 56766110, 8 CPUs, 32 GB, no GPU):

| Check (run in `starter/`) | Output | Wall time |
|---|---|---|
| `python mario_env.py` | `MARIO_ENV_OK` | 0.49 s |
| `python ddqn.py` | 4 sanity checks passed (QNet, ReplayBuffer, DDQN target, Agent) | 7.56 s |
| `python verify.py pretrained.pt` | `STAGES CLEARED: 2`, `GAME SCORE: 38650` | 4.60 s, peak RSS 750 MB |

`verify.py` gave the same numbers on a second run, so it is deterministic. It calls
`seed_everything(0)` and forces CPU. CUDA was not tested, because this node has no GPU
(`torch.cuda.is_available() == False`). That is left for the first GPU allocation.

**Claims vs. reality.** The prediction held: 2 stages cleared, as the README says.

**Wall-clock note.** The two `uv pip install` commands took 5 min 10 s and 5 min 29 s. Most of that
was downloading to and copying onto WekaIO, since uv cannot hardlink from its cache in `/home`.

---

## step01 — vectorised env, correctness tests, throughput on 8 CPUs; A100 job queued (2026-11-30)

**Housekeeping** (commit d13f018):
- Repo-local git identity is now Omar Bahaeldin Abdalla <omar.abdalla.1@kaust.edu.sa>.
- `UV_CACHE_DIR=/ibex/user/$USER/.cache/uv` added to `~/.bashrc` (backup at
  `/ibex/user/abdaob0b/.bashrc.bak-2026-11-30`). The old cache in /home was deleted: home quota went
  from 10017M to 649M.
- CLAUDE.md starter rules replaced as requested. No git remote yet (Omar chose to skip it).

**Decisions.**
- **Auto-reset mode: SAME_STEP.** Gymnasium's default on our env is NEXT_STEP (confirmed by test). In
  that mode the step after an episode ends is a dummy step: the action is ignored and the reward is
  0. With 128 envs we would have to mask those steps out of the replay buffer and out of the step
  budget. In SAME_STEP mode every vector step is N real transitions. The one rule is that s' of a
  finished env comes from `infos['final_obs']` (`real_next_obs`). This matters for DRND/RND,
  which compute the intrinsic reward on s'.
- **Lives: LifeInfo wrapper.** `info['life']` is one step late on some deaths (2 of 600 steps in
  test a). The wrapper reads `current_life(env)` inside the worker and applies `train.py`'s rule.
- **Workers use `forkserver`**, because forking a parent that has already initialised CUDA is unsafe.
- **Scheduler limits.** Ibex caps CPUs per GPU (V100: 12 hard / 6 soft; A100: 16), and
  `--test-only` start estimates were about 40 h ahead. The GPU part therefore went to an sbatch job
  (56770543: 1 A100, 16 CPUs) instead of an interactive allocation. See `docs/ibex_notes.md` §2.

**Expected.** Throughput grows linearly in N up to the number of allocated physical cores, then flat.

**Observed** (cn504-24, AMD EPYC 9655, 8 CPUs, 1 thread per core, Slurm job 56766110):

| N envs | total steps | wall (s) | steps/s | per env | speed-up | CPU util |
|---|---|---|---|---|---|---|
| 1 | 20,000 | 37.6 | 532 | 532 | 1.00× | 0.13 |
| 4 | 20,000 | 10.5 | 1,900 | 475 | 3.57× | 0.45 |
| 8 | 20,000 | 8.9 | 2,259 | 282 | 4.24× | 0.54 |

**Claims vs. reality.** Partly wrong. Scaling is near linear up to 4 envs (89% of ideal) but already
bends at N = 8 = cores (53% of ideal). CPU utilisation is only 0.54, so the cores are not all busy.
The bottleneck is not raw CPU, at least not on all cores. **Unverified hypothesis:** the single
parent process and the synchronous step barrier (every vector step waits for the slowest worker).
The 16-CPU A100 run (1, 8, 16, 32 envs) will show whether more cores help.

**Reward scale, random play** (shaped=True, 16 envs, 50,000 steps, `results/smoke/reward_stats_cpus8.json`):
- Per-step reward: min -30, p5 -1, median 4, mean 3.5, p95 11, max 12. Rewards > 100: **0**. Random
  play never clears 1-1, so the +500 stage bonus never appears. Its scale is about 40× the largest
  normal step reward.
- Reward on the step a life is lost: n = 191, mean -13.2, range -30 to -6. That is -25 plus the
  step's movement and time terms; the penalty lands on the same step because animations are skipped.
- Reward on a stall kill (15 steps without moving right): n = 211, mean -15.7, range -22 to -15.
- Episodes: 236, of which 211 (89%) ended by stall kill and 25 by game over. Length: median 187,
  p5 100, p95 341, range 39 to 495.
- Furthest x: 899 in 1-1 (median episode max 597). No stage cleared.
- **Quirk:** after the last life is lost, the episode sometimes terminates one step later. That
  extra step has a reward of about -15. It shows up only at game over.

---

## step01b — A100 benchmark (job 56770543) and num_envs choice (2026-11-30)

**Job.** 1 A100-SXM4-80GB, 16 CPUs (AMD EPYC 7713P, 1 thread per core), node gpu203-23-r.
- Submitted 17:29:04, started 17:43:14: **queue wait 14 min 10 s** (`sacct`). The `--test-only`
  estimate had said about 40 h.
- Ran 2 min 6 s. Commit 4d95727.
- CUDA check passed: 4096² fp32 matmul in 8.8 ms (15.6 TFLOP/s), max |GPU − CPU| on 64 rows
  7.6e-4, peak GPU memory 277 MB.

**Throughput, random actions, 20,000 env steps per row:**

| host (CPUs) | N | steps/s | per env | speed-up vs N=1 | CPU util |
|---|---|---|---|---|---|
| CPU node, EPYC 9655 (8) | 1 | 532 | 532 | 1.00× | 0.13 |
| | 4 | 1,900 | 475 | 3.57× | 0.45 |
| | 8 | 2,259 | 282 | 4.24× | 0.54 |
| A100 node, EPYC 7713P (16) | 1 | 320 | 320 | 1.00× | 0.06 |
| | 8 | 2,041 | 255 | 6.37× | 0.41 |
| | 16 | **2,327** | 145 | 7.26× | 0.48 |
| | 32 | 2,227 | 70 | 6.95× | 0.47 |

**Decision: num_envs = 16 per training job (1 A100 + 16 CPUs).** Rule: the smallest N that reaches
≥ 90% of the best total steps/s on 16 CPUs. Best = 2,327 (N = 16), so the threshold is 2,094.
N = 8 gives 2,041 (88%, just short), so N = 16. Only N ∈ {1, 8, 16, 32} were measured, so an N
between 8 and 16 might also qualify.

**Claims vs. reality.**
- The prediction (linear up to the core count, then flat) is wrong on both hosts. Throughput levels
  off at about 2.2–2.3k steps/s whether 8 or 16 cores are allocated, and the cores are less than
  half busy. The single-env rates differ by 1.7× between the two CPUs, yet the plateaus are nearly
  equal. That points to a limit outside emulation, most likely the parent process (IPC and the
  synchronous barrier). Still unverified, but now better supported.
- Practical consequence: with this vector env, more CPUs do not buy more env throughput. About
  2.3k steps/s is our current ceiling per job.
- The random-play reward statistics are identical to the 8-CPU run (same seed): determinism holds
  across machines.

---

## step02a — DDQN baseline throughput and learner timings (2026-11-30)

**Prediction, written before running.** The starter DDQN, trained from scratch with 1 env, runs
**below the 1-env throughput of 532 steps/s**, and `agent.learn` takes **more than half** of its
wall time, because it does one gradient step (batch 32) per env step.

What would count against it: steps/s ≥ 532, or `env.step` taking more time than `agent.learn`.
Note that 532 steps/s was measured on the EPYC 9655 CPU node. The A100 node's CPU gives only
320 steps/s for 1 env, so the comparison on the A100 node is against 320.

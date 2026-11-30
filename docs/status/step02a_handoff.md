# step02a handoff (written 2026-11-30 ~17:58, before this Claude session's allocation ends ~19:00)

## The job

- **Job ID 56771672**, `slurm/bench_step02.sbatch`: 1 A100, 4 CPUs, 32 GB, walltime 45 min.
- Submitted from glogin at **2026-11-30 17:53:21**. At 17:58 it was still `PENDING (Priority)`.
  It is an sbatch job, so it survives this session ending.
- It runs `scripts/bench_learner.py`, then `scripts/bench_ddqn.py`, at commit 2dfe9b8 (code) or
  later (the docs-only WIP commits don't change code).

## Where its outputs land

| What | Path |
|---|---|
| Job log (stdout + stderr) | `runs/step02_bench/step02_bench-56771672.out` |
| Learner timings | `results/smoke/learner_times.csv`, `runs/bench_learner/0/summary.json` |
| DDQN baseline | `results/smoke/ddqn_bench.json`, `runs/bench_ddqn/2/summary.json` (seed 2 = `train.SEED`) |
| Ibex GPU stats (unreliable for memory, see `docs/ibex_notes.md`) | `dcgm/step02_bench/56771672/` (git-ignored) |

## How to check and collect

From the repo root on any login node (`sacct`/`squeue` are fine on a login node; no Python there):
```sh
sacct -j 56771672 -X -o JobID,State,ExitCode,Submit,Start,End,Elapsed,NodeList%14
squeue -j 56771672 -o "%.10i %.16j %.2t %.20S %R"     # while pending: estimated start
cat runs/step02_bench/step02_bench-56771672.out        # expect START ... CUDA lines, 6 learner rows,
                                                       # "unprofiled: ...", "profiled: ..." + split, END
cat results/smoke/learner_times.csv results/smoke/ddqn_bench.json
```
**Queue wait** = Start − Submit from `sacct`. It belongs in `PROJECT_LOG.md` and `docs/ibex_notes.md`.

## Done in step02a

- `.gitignore`: `docs/papers/*.pdf`.
- `PROJECT_LOG.md`: prediction written before running. The DDQN baseline runs below 532 steps/s
  (532 was the CPU node; the A100 node's 1-env rate is 320, so compare against 320), and
  `agent.learn` takes more than half the time.
- `scripts/bench_ddqn.py` (commit 2dfe9b8): runs the starter `train.train_agent` unchanged, with
  settings changed only through module attributes and `eps_start=1.0` on a copy of `CONFIG`.
  - A 300-step warm-up, then an unprofiled 50k run (steps/s) and a cProfile 50k run (split by
    direct callee of `train_agent`).
  - Records peak memory via `torch.cuda.max_memory_allocated` and `nvidia-smi`, and the GPU name.
  - Dev-checked on the CPU node with 600 steps: the split works (learn / select_action / env.step /
    store).
- `scripts/bench_learner.py` (commit 2dfe9b8): the starter MarioQNet online branch.
  - Times one Adam update at batch 32, 128, 256, 1024 and 4096.
  - Times 10 separate networks' forward passes at batch 1024.
  - 10 warm-up calls, then the median of 50 with `cuda.synchronize`.
  - Only compiled, not run: it needs CUDA.
- `slurm/bench_step02.sbatch`, submitted as 56771672.
- `docs/walkthroughs/step02a.md`: a draft without results.

## Remaining in step02a (after the job finishes)

1. Check that the job reached `END` with no Traceback. If `bench_learner.py` crashed (it never ran
   on a GPU before), fix it, dev-check, and resubmit.
2. Add a results section to `PROJECT_LOG.md`: GPU type; DDQN steps/s (unprofiled and profiled);
   the split table; peak memory both ways; learner medians; queue wait. Then **Claims vs. reality**
   against the prediction.
3. Add the results and their interpretation to `docs/walkthroughs/step02a.md`.
4. Commit the results files (`results/smoke/learner_times.csv`, `results/smoke/ddqn_bench.json`,
   `runs/*/summary.json`), write the STATUS REPORT to chat and to `docs/status/step02a.md`, commit.
5. Then stop. **Do not start step02b** (cost model) until Omar says so.

## Decisions and numbers not yet in PROJECT_LOG.md

- **cProfile on Python 3.13:** `profiler.runcall(train_agent, ...)` did not record `train_agent`, and
  its stats were dominated by import machinery. So the script uses `enable()`/`disable()` after a
  warm-up. `select_action` appears in the profile as torch's `decorate_context` (the `@torch.no_grad`
  wrapper); the script relabels it.
- **Gradient steps:** `train.CONFIG.min_buffer_size = 5_000`, so a 50k-step run makes 45,001 gradient
  steps; the first 5,000 env steps have no learning. Keep this in mind when reading steps/s.
- **Code size:** step02a added about 210 lines of code (244 insertions including the log text),
  above the ~155 I estimated.
- **Step02b inputs agreed with Omar** (to verify against `docs/papers/*.pdf` when step02b starts):
  - num_envs = 16;
  - PQN: minibatch 128 at 1 gradient step per 64 env steps, so 8 gradient steps per 512-transition
    rollout;
  - DRND: rollout length and minibatch count taken from https://github.com/yk7333/DRND and marked
    as such;
  - Explore-Go: K ≈ 0.4 × episode length, set from our measured episode lengths (median 187,
    p95 341 under random play).
- Queue wait for the previous A100 job (56770543): 14 min 10 s (already in the log).

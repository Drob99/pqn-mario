# Step 02a walkthrough: how fast is the baseline, and what does learning cost?

## Big picture

Step 02 decides which paper we can afford, given Ibex's limits. Its two halves:

- **02a (this step) measures three things on the real hardware** (1 A100):
  1. the **starter DDQN baseline's** training speed, and how its time splits between playing (the
     emulator) and learning (gradient steps);
  2. the GPU time of **one learner update** at the batch sizes the papers use;
  3. the GPU time of **10 forward passes** of fixed random networks, a stand-in for DRND's N = 10
     target networks.
- **02b (next) turns these numbers into a cost model.** Roughly: training steps/s ≈ 1 / (env time
  per step + learner time per step), then hours per run, then how long 15 runs take on P GPUs.

Prediction, written in `PROJECT_LOG.md` before running: the baseline is slower than the env alone,
and learning is more than half its time, because `train.py` does one batch-32 gradient step per env
step (`learn_every = 1`).

## Files in reading order

### `scripts/bench_ddqn.py`

**Goal:** time the *real* starter training loop, not a copy of it.

- **`configure_starter()`** changes settings only by assigning module attributes of the starter's
  `train.py`:
  - `INIT = None` trains from scratch, as CLAUDE.md requires for the baseline;
  - `OUT_DIR` points under `runs/`;
  - `EVAL_EVERY` and `SNAPSHOT_EVERY` are set above 50,000, so no evaluation games or checkpoints
    run inside the measured loop.
  - It returns a copy of `train.CONFIG` with `eps_start = 1.0`, made with `dataclasses.replace`.
    `CONFIG` itself is not modified.
  - `train.TOTAL_STEPS` is set for completeness, but `train_agent(cfg, total_steps)` takes the step
    count as an argument.
- **`warm_up()`**: 300 steps that include a few gradient steps (`min_buffer_size = 100`). The first
  call to anything in PyTorch pays one-time costs: lazy imports, CUDA context, cuBLAS handles. Those
  must not land in the measurement.
- **`timed_run()`**: seeds with the starter's `seed_everything(train.SEED)` and runs
  `train.train_agent(cfg, 50_000)`. It runs twice:
  - **unprofiled**: this gives the steps/s we report;
  - **profiled with `cProfile`**: this gives the split. cProfile adds overhead to every Python
    function call, so the profiled run is slower. That's why the clean steps/s comes from the other
    run.
  - We use `profiler.enable()`/`disable()` and not `runcall`. During the dev check on Python 3.13,
    `runcall` didn't record `train_agent` at all, and the stats were dominated by import machinery.
- **`time_split()`**: `pstats` gives, for every function, its cumulative time and who called it. We
  keep exactly the functions that `train_agent` calls *directly*:
  - `env.step`: the starter's `CourseFrameStack.step`, which gymnasium's `FrameStackObservation`
    implements;
  - `agent.learn`;
  - `agent.select_action`: it shows up as torch's `no_grad` wrapper, because it is decorated with
    `@torch.no_grad`;
  - `agent.store`, `current_life`, and a few others.

  Their cumulative times add up to about the loop's total.
- Note: `train.CONFIG.min_buffer_size = 5_000`, so `agent.learn()` returns at once for the first
  5,000 steps. That leaves 45,001 gradient steps in 50,000 env steps.
- **Peak GPU memory** is measured two ways:
  - `torch.cuda.max_memory_allocated()`: what PyTorch's tensors used at most;
  - `nvidia-smi --query-compute-apps`: what the process holds, including the CUDA context and
    PyTorch's cached memory, so it is always larger.

### `scripts/bench_learner.py`

- **`new_branch()`**: builds the starter `MarioQNet` and keeps its **online** branch, so the layer
  sizes are exactly the starter's: conv 8×8/4 → 4×4/2 → 2×2/1 (64 channels each), then 512 → 8.
- **`time_update(batch)`**: one Adam update.
  1. forward pass;
  2. `Q(s, a)` via `gather`;
  3. smooth-L1 loss against a random target;
  4. `zero_grad`, `backward`, `step`.

  It uses batch sizes 32 (DDQN), 128 (PQN's minibatch), 256, 1024 and 4096. Inputs are uint8 on the
  GPU, as the replay buffer provides them. The `/255` happens inside the network, as in the starter.
- **`time_target_forwards()`**: 10 separate networks, each run once on the same batch of 1024 with
  `no_grad`. This stands in for DRND, which feeds every observation through N = 10 fixed random
  target networks.
- **`median_ms()`**: 10 warm-up calls, then 50 timed calls with `torch.cuda.synchronize()` after each
  one. GPU work is asynchronous: without the synchronize we would time only the *launch* of the work,
  not the work itself. We report the median because it isn't pulled up by an occasional slow call.

### `slurm/bench_step02.sbatch`

- 1 A100 with 4 CPUs. The baseline uses a single env, so more cores wouldn't help, and 4 is well
  under the cap of 16 per A100.
- 45 minutes of walltime. It runs the learner bench, then the DDQN bench.
- Submitted as job 56771672.

## Results (job 56771672)

- **Hardware and wait:** A100-SXM4-80GB, AMD EPYC 7713P host. The queue wait was 30 min 34 s and
  the run took 11 min 28 s.
- **DDQN baseline: 155.8 env steps/s.** For scale, the emulator alone gives 320 steps/s on this
  CPU. Peak GPU memory is 379 MB of tensors; `nvidia-smi` shows the process holding 1.2 GB.
- **One learner update** costs about 1.6–1.9 ms for batches 32 to 256. At these sizes the GPU is
  mostly waiting on kernel launches, not computing. The cost starts to scale at 1024 (4.7 ms) and
  4096 (17.0 ms). Ten target forwards at batch 1024 take 16.5 ms.
- **The cProfile split is not reliable.** The direct callees' cumulative times add up to 114% of
  the wall time, which can't happen in a single-threaded loop. Each per-call value is believable on
  its own: `env.step` 3.1 ms matches the 1-env rate, `learn` is 3.9 ms per gradient step. But the
  percentages can't be trusted, so "learn is more than half" stays unproven. A fix for later: time
  `env.step` and `learn` directly with `perf_counter` around each call, instead of using cProfile.

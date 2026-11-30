# Step 01 walkthrough: many Mario games at once

## Big picture

The starter trainer (`starter/train.py`) plays **one** game and takes one step at a time. The papers
we are choosing between collect experience from **many** games at once: PQN uses 128 envs (Table 5),
and DRND uses M = 128 (Appendix D, Table 6). The NES emulator runs on the CPU, so "many games" means
"many CPU processes". This step builds that machinery, proves it doesn't corrupt the data, and
measures how fast it runs, which tells us how many CPUs and how much wall-clock a training run needs.

```
           parent process (trainer, later the GPU)
     actions ↓                         ↑ obs (N,4,64,84), reward (N,), terminated (N,), infos
  ┌──────────┬──────────┬───────── ... ┐
  worker 0   worker 1   worker 2        worker N-1
  LifeInfo(make_env())  ...  each one a full starter Mario game in its own process
```

Three things could silently go wrong, and each has a test:

- **(a) Lost lives.** `train.py` treats a lost life as the end of an episode for learning. It reads
  the life counter straight from the emulator, which the parent can't do once games live in other
  processes.
- **(b) Episode boundaries.** When one of the N games ends, it restarts on its own (auto-reset). If
  we pair "last frame of episode k" with "first frame of episode k+1" as one transition, the agent
  learns a jump that never happens.
- **(c) Frame stacking.** Each observation is 4 stacked frames. A new episode must start with a
  fresh stack, not with frames left over from the last episode.

## Files in reading order

### `scripts/env.sh`

`source scripts/env.sh` activates `.venv` and sets `PYTHONPATH=<repo>/starter:<repo>`. After that,
`from mario_env import make_env` imports the starter file directly, with nothing copied, and
`from src.vec_env import ...` imports our code. It's sourced in one place by every script and sbatch
file, as CLAUDE.md requires. Paths are absolute, so it works from any directory.

### `src/vec_env.py`

**`LifeInfo` (gym.Wrapper)**, which answers (a).
- `info['life']` is filled in by the emulator package. Its own docstring says the terminal info
  "can describe the trigger frame".
- We measured it: on 2 of 600 random steps, `info['life']` still showed the old count right after a
  death, so it was one step late.
- The wrapper runs *inside each worker*. It calls the starter's `current_life(env)` before and after
  every step and puts two things in `info`:
  - `lives`: the counter after the step;
  - `life_lost`: computed with exactly `train.py`'s rule. A life is lost if the counter changed and
    either went down or wrapped to 255. It wraps to 255 because the NES stores lives in one unsigned
    byte, and 0 − 1 = 255 at game over.
- In the trainer, the stored done flag will be `terminated or life_lost`, as in `train.py`.

**`make_vec_env(num_envs, start, one_stage, actions, seed)`**
- Builds `num_envs` copies of `LifeInfo(make_env(...))`.
- Uses a `SyncVectorEnv` for 1 env (no extra process needed) and an `AsyncVectorEnv` otherwise,
  with one worker process per game.
- `context="forkserver"`: Linux's default `fork` copies the parent process. If the parent has already
  started CUDA (a trainer will), the copy can deadlock or crash. `forkserver` starts workers from a
  clean helper process instead.
- `seed`: the emulator has no randomness (no random no-op starts in `make_env`), so the seed only
  affects the random actions drawn from `envs.action_space`.

**Auto-reset modes**, which answer (b). Gymnasium 1.4.0 has three
(https://farama.org/Vector-Autoreset-Mode). Take an episode that ends at step t:

| step | NEXT_STEP (gymnasium default) | SAME_STEP (our choice) |
|---|---|---|
| t | returns last obs, `terminated=True` | returns the **next episode's first obs**, `terminated=True`; the real last obs is in `infos['final_obs']` |
| t+1 | **dummy step**: the action is ignored, reward 0, returns the first obs | a normal step of the new episode |

Why SAME_STEP:
- Every vector step gives N real transitions. In NEXT_STEP mode, each episode end wastes one step
  per env. Those dummy steps would have to be masked out of the replay buffer, and we'd have to
  decide whether they count toward the step budget.
- The one rule we have to remember: a finished env's s' is `infos['final_obs'][i]`, not `obs[i]`.
  **`real_next_obs()`** applies that rule.
- For a DQN-style target, `y = r + γ (1 − done) max_a Q(s', a)`, s' of a terminal transition is
  multiplied by 0, so it hardly matters there. But RND/DRND compute their intrinsic reward *on s'*.
  So s' must always be the real frame.

**`real_info(infos, key, done)`**: the same idea for `info`. For a finished env, `infos[key]`
already describes the reset, and the finished step's value is in `infos['final_info'][key]`.
Gymnasium marks which envs carry a key with a boolean array `infos['_' + key]`.

### `scripts/test_vec_env.py`

The key trick: the emulator is **deterministic**. So a vector env and plain single envs stepped in
this process, given the same actions, must produce identical numbers. The single envs are the ground
truth.

- `test_lives` (a):
  - 600 random steps on one env;
  - counts how often `info['life']` differs from `current_life` (2 times);
  - asserts that our `info['lives']` and `info['life_lost']` always match `current_life` and the
    `train.py` rule.
- `test_default_autoreset_is_next_step` (b): shows that gymnasium's default really is NEXT_STEP on
  our env, by checking the dummy step's reward of 0 and its reset obs.
- `test_lockstep` (a, b, c):
  - 3 async envs against 3 reference envs, for 1500 steps (22 episode ends, 9 lost lives);
  - asserts that rewards, flags and `life_lost` agree on every step;
  - at every episode end, asserts that s' from `real_next_obs` equals the reference's true last obs
    and that `obs` already equals the reference's reset obs;
  - checks that a fresh episode's 4 frames are identical (a restarted stack);
  - on all other steps, checks `obs_next[:3] == obs[1:]`: the stack shifts by one frame.
- I also checked that the test can fail: replacing `real_next_obs` with the naive "use `obs`" makes
  `test_lockstep` fail.

### `src/runinfo.py`

Small helpers so every run records the same metadata (CLAUDE.md compute rules):
- `git_commit()`: the hash, with `-dirty` if tracked files have uncommitted changes;
- `machine_info()`: host, CPU model, CPUs usable (`os.sched_getaffinity`), Slurm job id;
- `write_json()`.

### `scripts/bench_env.py`

- **`measure_throughput`**:
  1. 50 untimed warm-up steps.
  2. Then `ceil(20000 / N)` timed vector steps with random actions. Throughput = total env steps
     (summed over envs, as CLAUDE.md requires) / wall time.
  3. CPU utilisation = CPU seconds used by the parent and all workers (read from
     `/proc/<pid>/stat`) / (wall time × allocated CPUs). A value of 1.0 means every allocated core
     was busy the whole time.
- **`reward_stats`**: a separate, untimed run of 16 envs × 50k steps with the training reward
  (`shaped=True`). It records:
  - reward percentiles;
  - how many rewards exceed 100 (the +500 stage bonus);
  - the reward on life-lost steps and on stall kills;
  - episode lengths and why episodes ended;
  - the furthest x, using the starter's `StageTracker` (reused, not rewritten).
- **The game-over quirk.** When the last life is lost, the episode sometimes terminates *one step
  later*, because the env's own termination check also uses the lagging counter. So "game over" is
  detected by `lives == 255` at the terminal step.
- **Stall kill.** The starter's training reward ends an episode with −15 after 15 steps without
  moving right (`nes_py/course_episode.pxi`, lines 52–55). Random play hits it a lot: 89% of
  episodes.

### `scripts/check_cuda.py`, `scripts/plot_throughput.py`, `slurm/bench_env.sbatch`

- **`check_cuda.py`**: `torch.cuda.is_available()`, the GPU name, a 4096² matmul (timed and checked
  against the CPU) and the peak GPU memory.
- **`plot_throughput.py`**: steps/s against N for each allocation, with the ideal line N × (1-env
  rate).
- **`bench_env.sbatch`**: 1 A100 with 16 CPUs (the cap is 16 per A100), 15 minutes. It runs the
  CUDA check, the benchmark for N = 1, 8, 16 and 32, and the plot. It's submitted as **job
  56770543**.

## Results so far (8 CPUs, AMD EPYC 9655)

| N | steps/s | speed-up | CPU util |
|---|---|---|---|
| 1 | 532 | 1.00× | 0.13 |
| 4 | 1,900 | 3.57× | 0.45 |
| 8 | 2,259 | 4.24× | 0.54 |

The prediction was linear up to 8 cores. It held up to 4 envs and bent at 8. The cores were only
54% busy, so the limit is somewhere other than raw emulation. My guess, not yet tested: the single
parent process and the synchronous barrier. Every vector step waits for the slowest of the N games,
and a game that resets takes longer that step.

For a sense of scale: at about 2,300 steps/s, 10M env steps take about 72 minutes of pure
environment time, before any learning.

## How to reproduce

```sh
source scripts/env.sh
python scripts/test_vec_env.py                 # -> VEC_ENV_TESTS_OK
python scripts/bench_env.py --num-envs 1 4 8   # -> results/smoke/*_cpus8.*, runs/bench_env_cpus8/0/summary.json
python scripts/plot_throughput.py              # -> results/smoke/env_throughput.png
# from glogin:
sbatch slurm/bench_env.sbatch                  # -> runs/step01_bench/step01_bench_env-<jobid>.out
```

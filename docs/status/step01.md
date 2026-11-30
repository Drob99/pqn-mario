```
STATUS REPORT — step01
Goal of this step:
  Housekeeping (git identity, uv cache, CLAUDE.md rules). Build a vectorised Mario env, prove it is
  correct (lives, auto-reset, frame stack), measure env throughput and the reward scale under random
  play. Per Omar's revised instructions: CPU work on this 8-CPU allocation; the GPU part goes to an
  sbatch job on 1 A100 with 16 CPUs.

What I built:
  scripts/env.sh              venv + PYTHONPATH=<repo>/starter:<repo>, sourced by every script/sbatch
  src/vec_env.py              make_vec_env (Async/Sync, SAME_STEP auto-reset, forkserver workers),
                              LifeInfo wrapper (lives / life_lost in info), real_next_obs, real_info
  scripts/test_vec_env.py     tests (a) lives, (b) auto-reset, (c) frame stack
  src/runinfo.py              git hash, machine info, json writer for run summaries
  scripts/bench_env.py        steps/s vs num_envs (--num-envs), random-play reward statistics
  scripts/check_cuda.py       CUDA check: availability, GPU name, matmul vs CPU, peak memory
  scripts/plot_throughput.py  results/smoke/env_throughput.png (steps/s vs N, with the ideal line)
  slurm/bench_env.sbatch      1 A100, 16 CPUs, 15 min: CUDA check + bench N=1,8,16,32 + plot
  docs/ibex_notes.md          + GPU-node core counts (docs) + [observed, not in docs] CPU-per-GPU caps
                              and start-time estimates
  requirements.lock.txt       + matplotlib 3.11.2
  Removed slurm/step01_smoke.sh (srun wrapper; the scheduler refused it because of the caps)

How I verified it (cn504-24, Slurm job 56766110, AMD EPYC 9655, 8 CPUs, 1 thread per core):
  source scripts/env.sh && python scripts/test_vec_env.py      (13.4 s)
    (a) 600 steps, 3 lives lost; info['life'] != current_life on 2 steps; info['lives'] always correct
    (b) default autoreset_mode = NextStep confirmed (dummy step: action ignored, reward 0, reset obs)
    (b,c) SAME_STEP, 3 async envs x 1500 steps identical to 3 single reference envs; 22 episode ends,
          9 lives lost; s' at every episode end = true last obs; frames shift by one and restart at reset
    VEC_ENV_TESTS_OK
  Mutation check: replacing real_next_obs with "use obs" -> test_lockstep fails (caught)
  python scripts/bench_env.py --num-envs 1 4 8                 (75.8 s, 110,000 env steps)
  git diff --stat 83456df -- starter/                          -> empty

Results / measurements:
  Throughput, random actions, 20,000 env steps each (results/smoke/env_throughput_cpus8.csv):
    N   steps/s   per env   speed-up   CPU util
    1     532       532      1.00x      0.13
    4   1,900       475      3.57x      0.45
    8   2,259       282      4.24x      0.54
  Plot: results/smoke/env_throughput.png (8-CPU series; job 56770543 will add the 16-CPU series)
  Reward, random play, shaped=True, 16 envs x 50k steps (results/smoke/reward_stats_cpus8.json):
    per step: min -30, p5 -1, median 4, mean 3.5, p95 11, max 12; rewards > 100: 0 (no +500 seen)
    on life lost: n=191, mean -13.2, range -30..-6 (-25 penalty + movement/time terms, same step)
    on stall kill: n=211, mean -15.7, range -22..-15
    episodes: 236 (211 stall kill, 25 game over); length median 187, p5 100, p95 341, range 39..495
    furthest x: 899 in 1-1 (median episode max 597); 0 stages cleared
  Run summary: runs/bench_env_cpus8/0/summary.json (config, commit c66079d, seed, steps, wall, steps/s)

Expected vs. observed:
  Expected: throughput linear in N up to the number of allocated physical cores (8), then flat.
  Observed: near linear up to 4 (89% of ideal) but already bending at 8 = cores (53% of ideal), with
  the cores only 54% busy. The prediction is partly wrong; the limit is not raw emulation on all
  cores. Unverified guess: the single parent process plus the synchronous barrier (each vector step
  waits for the slowest game).

Surprises / risks:
  - Ibex caps CPUs per GPU, and the docs don't say so: V100 hard max 12 (asks for 6 or fewer), A100 16.
    A 1-GPU job with 32 CPUs is impossible on V100/A100. The interactive 16/32-CPU V100 srun calls
    were refused at submission, so no GPU time was used.
  - sbatch --test-only gave start estimates about 40 h ahead for everything (even CPU-only). The real
    job's estimate is 18:18 today, so treat those as worst case.
  - info['life'] is one step late on some deaths. LifeInfo fixes this for learning, but after the
    LAST life the env terminates one step late: an extra terminal transition with reward about -15.
    The trainer step should decide whether that step matters.
  - Random play: 89% of episodes end by the stall kill (15 steps without moving right). The +500
    stage bonus is about 40x the largest normal reward; reward scaling or clipping is a choice for
    the trainer step.
  - This Claude session's shell started before the ~/.bashrc edit, so one `uv pip install` re-created
    a 71 MB cache in /home. I deleted it. New shells use /ibex/user/$USER/.cache/uv (verified).
  - Step size: about 540 new lines of code across 7 commits. CLAUDE.md asks for about 200 per step;
    I should have proposed a split up front.
  - The venv's Python interpreter lives in /home/abdaob0b/.local/share/uv/python (about 100 MB, read
    by every job); it was not moved.

Questions for Omar:
  1. Job 56770543 gives 1/8/16/32 envs on 16 A100-node CPUs. If scaling stays poor, should the next
     step profile the parent bottleneck (e.g. envs per worker, or SyncVectorEnv inside each worker)
     before choosing num_envs?
  2. Do you want the venv's Python interpreter moved off /home too (UV_PYTHON_INSTALL_DIR)?
  3. Git remote: still none. Give me the URL when you want one.

Suggested next step: collect job 56770543 (runs/step01_bench/step01_bench_env-56770543.out,
  results/smoke/*_cpus16.*), update the plot and table, then decide num_envs and CPUs per job.

Walkthrough:             docs/walkthroughs/step01.md
Commit:                  the last step01 commit. A file cannot contain its own commit's hash, so look it
                         up: git log -1 --format=%h -- docs/status/step01.md
```

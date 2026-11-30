```
STATUS REPORT — step02a
Goal of this step:
  Measure the starter DDQN baseline's training speed and time split, and the GPU cost of learner
  updates and of DRND-style target forwards, on 1 A100 (inputs for the step02b cost model).

What I built:
  scripts/bench_ddqn.py        starter train.train_agent unchanged (module attributes + eps_start=1.0
                               on a copy of CONFIG); warm-up, unprofiled 50k run, cProfile 50k run
  scripts/bench_learner.py     MarioQNet online branch: Adam update at batch 32/128/256/1024/4096;
                               10 target forwards at batch 1024; median of 50 after 10 warm-ups
  slurm/bench_step02.sbatch    1 A100, 4 CPUs, 45 min -> job 56771672
  docs/status/step02a_handoff.md  handoff written before the session end
  .gitignore                   + docs/papers/*.pdf

How I verified it:
  Dev check on CPU node (cn504-24): 600-step profiled run, split by callee works.
  sbatch slurm/bench_step02.sbatch (job 56771672, A100-SXM4-80GB, EPYC 7713P, gpu202-02-r) -> COMPLETED 0:0
  git diff --stat 83456df -- starter/  -> empty

Results / measurements:
  Queue wait 30 min 34 s (submit 17:53:21, start 18:23:55); run 11 min 28 s.
  DDQN baseline (from scratch, 50k env steps, 45,001 gradient steps):
    155.8 steps/s unprofiled; 142.2 profiled
    peak GPU memory: torch 378.9 MB; nvidia-smi 1,226 MiB for the process
    cProfile split (s / % of 351.6 s): learn 174.3 / 49.6, env.step 157.4 / 44.8,
      select_action 58.7 / 16.7, store 9.6 / 2.7  -> sums to 114%: NOT reliable
  Learner, one Adam update (median ms): b32 1.61, b128 1.78, b256 1.90, b1024 4.74, b4096 17.02
  10 target forwards, batch 1024: 16.50 ms
  Files: results/smoke/ddqn_bench.json, results/smoke/learner_times.csv, runs/bench_ddqn/2/summary.json,
         runs/bench_learner/0/summary.json, runs/step02_bench/step02_bench-56771672.out

Expected vs. observed:
  Expected: baseline below the 1-env rate (532 CPU node / 320 A100 node), and learn > 50% of time.
  Observed: 155.8 steps/s, below both (holds). learn = 49.6% by cProfile, but the split
  overcounts, so "learn > half" is neither confirmed nor refuted.

Surprises / risks:
  - cProfile cumulative times exceed the wall time (114%). runcall also failed to record train_agent
    on Python 3.13. Measure the split with perf_counter around env.step / learn instead.
  - Learner updates up to batch 256 all cost about 1.6-1.9 ms (launch-bound), so a larger minibatch
    is nearly free per update. Relevant for PQN (minibatch 128).
  - Queue wait was 30.6 min this time (14.2 min for job 56770543).
  - step02a code is about 210 lines, above my ~155 estimate.

Questions for Omar:
  1. Should step02b begin by re-measuring the DDQN split with perf_counter (a few lines, no starter
     edit: wrap env.step / agent.learn via a subclass or wrapper), or is the per-call estimate enough?

Suggested next step: step02b, the cost model (after verifying PQN/DRND/Explore-Go settings in docs/papers).

Walkthrough:             docs/walkthroughs/step02a.md
Commit:                  the commit that adds this file. A file cannot contain its own commit's
                         hash, so look it up: git log -1 --format=%h -- docs/status/step02a.md
```

```
STATUS REPORT — step02b
Goal of this step:
  Estimate, from measured numbers and each paper's update schedule, how fast PQN, DRND and
  Explore-Go train on Ibex, and the largest step budget B for 15 runs within 0.7 x H.

What I built:
  scripts/cost_model.py        numpy-only cost model: per-paper ms per env step, Explore-Go exploration
                               fraction from step-01 episode lengths, batch makespan, largest B (sweep + exact)
  results/smoke/cost_table.md  assumptions table (value + source), speed table, B table with baseline share,
                               hand-written paragraph per paper (kept when the script regenerates tables)
  docs/ibex_notes.md           Claude now runs in 3-day CPU allocation 56786990 (cn509-07-l, 8 CPUs),
                               ends 2026-12-03 21:55; GPU sbatch from a compute node accepted (--test-only)
  PROJECT_LOG.md               prediction (committed before running), paper corrections, results, claims

How I verified it:
  Papers: text extracted with ghostscript (gs -sDEVICE=txtwrite; poppler is not on Ibex).
  DRND authors' code: curl of online/{config.conf,train.py,agents.py,model.py}, commit e1ea983, grep:
    config.conf l.9-10, 24-25: NumEnv 128, NumStep 256, Epoch 4, MiniBatch 4
    agents.py l.32 num_target=5 (not passed by train.py l.68-85); l.102-110 targets re-run per minibatch;
    l.140 one combined loss (PPO + predictor)
  source scripts/env.sh && python scripts/cost_model.py   (on cn509-07-l, 0.76 s)
  Hand check, PQN P=3 H=24: (16.8 - 5 x 0.5) / ((6.418 + 4 x 0.558) ms / 3600) = 5.95M -> table 5.95M
  Re-run after adding the hand-written section: output file byte-identical (diff empty)
  git diff --stat 83456df -- starter/  -> empty

Results / measurements:
  run type                          ms/env step  steps/s  x DDQN
  DDQN baseline (measured)            6.418        156     1.00
  PQN                                 0.558      1,792    11.50   (env 77%, act <=18%, learn 5%)
  DRND                                0.649      1,540     9.88   (env 66%, act <=15%, targets 12%, updates 6%)
  Explore-Go, counted in B            5.332        188     1.20   (K=136, f=0.33 of steps exploring)
  Explore-Go, not counted (paper)     7.951        126     0.81
  Largest sweep B with makespan <= 0.7H (exact B* in results/smoke/cost_table.md):
                     H=24h   H=48h   H=72h     baseline share
    PQN   P=3/6/12   5M      10M     10M       74/85/92%
    DRND  P=3/6/12   5M      10M     10M       71/83/91%
    EG counted       1M/2M/2M  2M/5M/5M  5M/10M/10M   23/38/55%
    EG not counted   1M/2M/2M  2M/5M/5M  2M/5M/10M    17/29/45%

Expected vs. observed:
  "PQN >= 8x faster than DDQN": holds (11.5x; estimate from measured parts).
  "Baseline runs set the largest B for every paper": holds for PQN and DRND (71-92% of makespan),
  FAILS for Explore-Go: it keeps DDQN's one update per step, so its 12 runs dominate (17-55%).

Surprises / risks:
  - Corrections to the prompt inputs: DRND Table 6 M=128 is the number of envs, not a minibatch; the
    authors' code re-runs the targets in every minibatch (5 target passes per sample, not 1), and uses
    N=5 by default although the paper says N=10 (we use 10).
  - No episode timeout in the starter env, so Explore-Go's K uses p95 random-play length (341) -> 136.
  - Acting cost is an upper bound (batch-32 update time); 15-18% of PQN/DRND.
  - DRND authors compute intrinsic reward every vector step; copied literally, ~570 steps/s (still 3.7x DDQN).
  - P=12 jobs x 16 CPUs = 192 CPUs at once; queue wait may exceed the 30 min assumed.
  - cost_model.py is 202 lines, at the ~200 limit.

Questions for Omar:
  1. N for DRND: paper's 10 (used here) or the authors' code default 5?
  2. Which (paper, P, H) do you want? With PQN or DRND, B = 5M fits 24 h at any P, and 10M fits 48 h.
  3. Explore-Go: should exploration steps count in B (ours) or not (paper)?

Suggested next step: step03, choose the paper and B, then a short GPU smoke run of its training loop.

Walkthrough:             docs/walkthroughs/step02b.md
Commit:                  the commit that adds this file. A file cannot contain its own commit's
                         hash, so look it up: git log -1 --format=%h -- docs/status/step02b.md
```

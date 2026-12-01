```
STATUS REPORT — step05
Goal of this step:
  Explore-Go smoke test on CPU, no learning: does the pure-exploration phase give diverse start states
  in Mario at an affordable share of the step budget? (Checks the precondition, not the paper's
  generalisation claim.) Plus: the GPU resubmissions Omar approved during the step.

What I built:
  src/explore_go.py            ExploreGo wrapper: reset = reset + k ~ U{0..K} policy steps; a phase that
                               loses a life / stall-kills / game-overs / hits the 2-1 guard is discarded
                               (reset, redraw k) but counted; info['explore_go'] = {k, phase_steps, discarded};
                               uniform_policy, right_biased_policy (right actions 3x weight, P(right)=0.75)
  scripts/bench_explore_go.py  7 configs (k=0; uniform / right-biased x K 50, 136, 300) x 500 starts from 1-1,
                               then an untrained (uniform) agent plays each episode out; table, json, plot
  results/smoke/explore_go.md, explore_go.json, explore_go_start_x.png
  PROJECT_LOG.md               prediction (first), resubmissions, mistake, PQN measured speed, results, claims

How I verified it:
  Dev check: run_config 10 episodes -> k=0 all at x=40, 0 discards; right-biased K=136 discards 3 (life_lost),
    phase steps 82 > K/2 (discards counted).
  source scripts/env.sh && python scripts/bench_explore_go.py   (CPU allocation, 12 min 54 s) -> exit 0
  Plot inspected: piles at ~580-600, nothing past ~900.
  git diff --stat 0caf77d -- starter/  -> empty

Results / measurements (500 starts each; phase share for an untrained agent):
  policy        K    start x p25/p50/p95   discarded (of attempts)  causes                  phase share
  -             0    40 / 40 / 40          0%                       -                       0%
  uniform       50   56 / 115 / 306        2.9% (515)               life 9, stall 6         12.5%
  right_biased  50   94 / 200 / 410        9.4% (552)               life 52                 14.9%
  uniform       136  126 / 274 / 594       27.5% (690)              life 156, stall 34      36.4%
  right_biased  136  186 / 340 / 722       34.3% (761)              life 186, stall 75      38.6%
  uniform       300  154 / 382 / 722       59.9% (1247)             life 445, stall 302     64.3%
  right_biased  300  178 / 380 / 722       70.8% (1713)             life 646, stall 567     66.2%
  Pure-exploration policy in the paper: uniform random (F.1 PPO; App. C SAC/RAD); argmax U(s,a) of the DQN's
  intrinsic head (F.2 DQN); separate PPO agent on intrinsic reward (F.2 PPO, Alg. 2); separate E3B agent (F.3 APPO).
  GPU jobs (resubmitted 22:58:55, A100|V100): 56792596 PQN array (12 CPUs, 45 min): task 0 RUNNING on
  V100-SXM2-32GB, 1-5 pending; 56792597 DDQN ref RUNNING on V100-SXM2-32GB.

Expected vs. observed:
  "Right-biased, K >= 136 spreads starts over a large part of 1-1": partly wrong. Spread 40 -> ~720 vs a single
  point, but only over the stretch random play reaches; K=300 and the right bias don't extend it.
  "20-40% of env steps to the phase": holds at K=136 (36-39%), fails at K=300 (64-66%). Mechanism wrong:
  discards are mostly lost lives, not stall kills.

Surprises / risks:
  - Mistake: I scancel-ed PQN task 56791457_0 after it had started (4 min 39 s on an A100); squeue had shown R.
    Partial logs kept in runs/pqn_smoke_cancelled/.
  - That partial run measured PQN at ~760 env steps/s (A100, 16 CPUs), not the 1,792 of the step02b model:
    ~4.9x DDQN, not 11.5x. The step02b affordable-B table is too optimistic for PQN.
  - Both running jobs landed on V100s with 12 (PQN) CPUs: PQN may be well below 760 steps/s; 45 min covers
    1M steps only above ~370 steps/s.
  - Explore-Go "phase share" assumes an untrained agent's episode length (~130-180 steps).
  - The hand-written-section preservation in explore_go.md was not re-tested (same pattern as cost_model.py).

Questions for Omar:
  1. If PQN tasks on V100 time out at 45 min, resubmit them A100-only, or with a longer walltime?

Suggested next step: 03b, analyse the PQN smoke runs and the DDQN reference when they finish.

Walkthrough:             docs/walkthroughs/step05.md
Commit:                  the commit that adds this file. A file cannot contain its own commit's
                         hash, so look it up: git log -1 --format=%h -- docs/status/step05.md
```

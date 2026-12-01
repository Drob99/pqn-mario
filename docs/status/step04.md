```
STATUS REPORT — step04
Goal of this step:
  DRND Part A, no RL: does the DRND bonus fall with visit count on Mario frames, does b2 track
  1/sqrt(n) (Lemma 4.3), and is DRND's correlation with n stronger than RND's (§5.1, Fig. 4)?
  Plus: Omar's CLAUDE.md rule and log notes.

What I built:
  src/drnd.py                 DRND module: N fixed random targets + predictor (authors' model.py l.160-215),
                              mu (Eq. 1), B2 (Eq. 2), b1 (Eq. 6), b2 (Eq. 9 as agents.py l.79), b (Eq. 10),
                              loss Eq. 3 (one random target per sample); RunningMeanStd + normalise (train.py l.160)
  scripts/bench_drnd.py       100k-step stream (pretrained + eps 0.1, 2-1 guard), bins (stage, x//64), online
                              predictor training, 4 checkpoints, Spearman, log-log plot, normalised bonus
  results/smoke/drnd_bonus.md (table + hand-written answers), drnd_bonus.json, drnd_bonus_vs_n.png
  CLAUDE.md                   Compute rules: never scancel a running (R) job without asking Omar
  PROJECT_LOG.md              Omar's step05 decisions, prediction (first), PQN completion + speed correction,
                              results, claims vs. reality

How I verified it (cn509-07-l, CPU):
  Assert in bench_drnd.py: N = 1, alpha = 1 bonus == ||f_theta(x) - f_bar(x)||^2 (RND, §4.5) -> passes
  Spearman helper: [1..4] vs increasing -> 1.0, vs decreasing -> -1.0, ties handled (0.949)
  Dev run, 3,000 steps -> 76 bins, finite bonuses; timing scaled to ~16 min -> run on CPU
  source scripts/env.sh && python scripts/bench_drnd.py   (12 min 19 s) -> exit 0, plot inspected
  git diff --stat 0caf77d -- starter/  -> empty

Results / measurements:
  Stream: 100k steps over 1-1..1-3, 111 bins, n from 1 to 2,332 (median 983)
  Spearman(bonus, n)    10k     25k     50k     100k
    DRND b             -0.35   -0.37   -0.45   -0.47
    DRND b1            -0.35   -0.37   -0.44   -0.45
    DRND b2            -0.16   -0.06   -0.11   -0.13
    RND b              -0.37   -0.41   -0.50   -0.51
  log-log slope at 100k (n >= 100): DRND b -0.20, b1 -0.32, b2 -0.02 (Lemma 4.3: -0.5); RND b -0.42
  Normalised bonus per step (authors' scaling): DRND 0.019 (p95 0.045), RND 0.011; stream extrinsic mean +10.5
  PQN smoke 56792596: all 6 tasks COMPLETED on V100-SXM2-32GB, 1,000,448 steps each, 0 guard events,
    1,085-1,402 steps/s; DDQN ref 56792597 still RUNNING (V100) at 23:40.

Expected vs. observed:
  "Bonus decreases with n for both": holds, moderately (rho -0.35 to -0.51, large scatter).
  "b2 tracks 1/sqrt(n) only for large n": fails - b2 is flat everywhere (slope -0.02 for n >= 100).
  "DRND at most modestly stronger than RND": fails in direction - RND slightly stronger at every checkpoint.

Surprises / risks:
  - Lemma 4.3 needs exact repeated states; on Mario frames (bins of distinct frames, a generalising
    predictor) b2 carries no count information. The paper's 1/sqrt(n) evidence is from one-hot toy data.
  - With the paper's coefficients the bonus is ~1-2% of a clipped extrinsic step (~0.2% unclipped):
    DRND would barely change PQN/PPO learning on Mario without a much larger intrinsic coefficient.
  - My "PQN ~760 steps/s" was node-specific: V100 nodes (Intel, 12 CPUs) ran 1,085-1,402 steps/s.
  - One seed, 100k steps, coarse 64-px bins, no 25% predictor mask: a smoke test, not a result.
  - ~236 lines (drnd.py 85, bench_drnd.py 151), above ~200.

Questions for Omar:
  1. Given b2 carries no count signal here and the bonus is tiny next to Mario's dense reward, is DRND
     Part B (PPO + DRND) still worth building, or should 03b (PQN analysis) decide the paper first?

Suggested next step: 03b, analyse the PQN smoke runs (all 6 done) against the DDQN reference when it finishes.

Walkthrough:             docs/walkthroughs/step04.md
Commit:                  the commit that adds this file. A file cannot contain its own commit's
                         hash, so look it up: git log -1 --format=%h -- docs/status/step04.md
```

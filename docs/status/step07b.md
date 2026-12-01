STATUS REPORT — step07b
Goal of this step:
  (a) Apply the pre-registered pre-flight and 03b LN criteria to pqn_mario (56818353), on the 06b axes.
      Add the verify.py reporting rule to PROJECT_LOG.
  (b) Gradient-clipping stress test: pqn_mario with clipping OFF, LN on/off x 2 seeds, criterion
      pre-registered before code (dfc2a69); report the 2x2 (LN x clipping) table.

What I built:
  src/pqn.py                    max_grad_norm: float | None (None = no clip, pre-clip norm still logged);
                                clean stop on non-finite values (stopped_nonfinite_at, no final.pt)
  scripts/train_pqn.py          STRESS_GRID (--grid stress) = MARIO_GRID with max_grad_norm=None
  scripts/test_pqn.py           test_no_clipping_and_nonfinite_stop
  slurm/pqn_stress.sbatch       array 0-3, A100|V100, 12 CPUs, 55 min
  scripts/analyse_pqn_smoke.py  load_runs(prefixed=...) (mario_/stress_ names), colours, grad-norm label
  scripts/analyse_preflight.py  (~130 lines) facts per run, pre-flight / 03b / stress verdicts, 2x2 table
                                -> results/smoke/preflight.md/.json, pqn_preflight_*.png, pqn_stress_*.png
  docs/walkthroughs/step07b.md

How I verified it (cn509-07-l, CPU):
  python scripts/test_pqn.py -> PQN_TESTS_OK; new test: None == clip 1e12 (identical weights), != clip 1e-3;
    lr=1e6 without clipping -> "non-finite update at 128 env steps ... stopping", no final.pt
  train_pqn.py --grid stress --print-grid -> 4 tasks, max_grad_norm None; --grid mario unchanged
  stress tasks 0 and 3 for 2,000 steps -> 2,048 steps, max_grad_norm None, LN on / off, finite
  sacct: 56818353_0-3 and 56819624_0-3 COMPLETED; 0 non-finite stops, 0 guard events
  python scripts/analyse_preflight.py -> exit 0; plots looked at; per-100k clear shares checked by hand
  git diff --stat 0caf77d -- starter/  -> empty

Results / measurements (seed 0 / seed 1):
  LN   clip | max|Q| raw whole run | TD loss raw last100k | first 1-1 clear   | clear share last100k
  on   10   | 1104.8 / 1046.1      | 598.8 / 566.6        | 419,264 / 322,688 | 0.690 / 0.682
  off  10   | 1241.1 / 1111.5      | 902.0 / 976.6        | 490,640 / 592,640 | 0.479 / 0.419
  on   off  | 1113.3 / 1020.8      | 465.9 / 584.6        | 241,376 / 118,720 | 0.769 / 0.625
  off  off  | 1084.5 / 1106.6      | 835.2 / 888.5        | 412,992 / 122,752 | 0.516 / 0.270
  Median pre-clip grad norm: LN-on 12-15, LN-off 25-34 (clipped or not).
  Plain DDQN for reference: first clear 151,894 / 105,424; share 0.806 / 0.783.
  Jobs: 56818353 (pqn_mario, 4 x V100); 56819624 (pqn_stress, 3 x A100 + 1 x V100).
  Figures: results/smoke/pqn_preflight_{max_x_vs_ddqn,q_abs_max,td_loss_grad_norm}.png,
           results/smoke/pqn_stress_{max_x_vs_ddqn,q_abs_max,td_loss_grad_norm}.png

Expected vs. observed (verdicts):
  Pre-flight: FAILS narrowly. Share passes (0.690, 0.682); first clear fails in seed 0 (419,264 > 400k).
  LN on vs off, clipping on (03b): VISIBLE as written. (i) one of 1,954 updates at 1,241 > 1,200 (fragile);
    (ii) gap 237 > seed gaps 22, 89. LN-off has the HIGHER max_x (max_x resets on clearing 1-1); on clear
    share, TD loss and grad norm LN-on is better.
  LN on vs off, clipping off (03b): NOT VISIBLE (gap 187 < LN-off seed gap 386; no |Q| > 1,200).
  Stress: "NO INSTABILITY WITHOUT LN OR CLIPPING" (as predicted).
  Predictions: pre-flight "near miss" right; "LN on/off not visibly different" wrong under clipping;
    stress prediction right.

Surprises / risks:
  - "First clear" is decided by single episodes: every run has 0-3 clears before 400k and sustained
    clearing starts ~500-600k in all 8. The pre-flight failure (419k vs 400k) and the early no-clip
    first clears (119k, 123k) both rest on one episode.
  - LN-on is ahead of LN-off on clear share in both clipping settings, but 2 seeds overlap
    (unclipped LN-on seed 1 at 600-700k: 0.12).
  - Clipping makes no visible difference in Mario at scale 1/15: it is not hiding a LayerNorm effect.
  - The pre-clip |Q| bound 1,200 ignores stage bonuses; all 8 runs sit at ~1,000-1,240 by the end, so
    a 1,200 rule will flip on noise as agents clear more.
  - verify.py rule logged: results reported once at the end, never used to choose settings.

Questions for Omar:
  1. For future criteria: use the share of clears in a window rather than "first clear", which is
     one episode?

Suggested next step: group decision on paper and B (SUMMARY.md + these pre-flight results).

Walkthrough:             docs/walkthroughs/step07b.md

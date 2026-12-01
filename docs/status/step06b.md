STATUS REPORT — step06b
Goal of this step:
  Analyse the overnight runs (PQN diag 56801439, DDQN family 56801440, eval 56801441), apply the two
  pre-registered criteria, and write results/smoke/SUMMARY.md (PLAN S6) with costs from MEASURED speeds.
  No paper chosen.

What I built:
  PROJECT_LOG.md                criteria committed first (c7ad9ce), then the results entry
  scripts/analyse_pqn_smoke.py  load_runs(experiments, ddqn_seeds), reward scale from summary.json,
                                plot file tag, windows with < 5 episodes not plotted (03b defaults unchanged)
  scripts/analyse_overnight.py  (158 lines) criteria, diag plots/table, eval table + plot, early stall
                                kills, cost from measured speeds -> overnight.md / overnight.json
  results/smoke/SUMMARY.md      per-paper answers, measured cost table, decision table (hand-written)
  results/smoke/pqn_smoke.md    update note with the finished DDQN reference row
  docs/walkthroughs/step06b.md

How I verified it (cn509-07-l, CPU):
  sacct: 56792597, 56801439_0-5, 56801440_0-2, 56801441 all COMPLETED 0:0; all 16 runs on V100-SXM2-32GB
  python scripts/analyse_pqn_smoke.py   -> ddqn_ref/0: 999,427 steps, clear share 0.806, first clear
                                           151,894, greedy final.pt clears 1-1 (1m28s)
  python scripts/analyse_overnight.py   -> exit 0 (2m05s); figures looked at; last-window spike found and
                                           fixed (MIN_EPISODES), plots redrawn
  Spot checks against eval_validation.json (3-1 end points 340-420: 9/14/14/16 of 20)
  git diff --stat 83456df -- starter/  -> empty

Results / measurements:
  PQN (first clear | share 300-400k | share last 100k), seed 0 / 1:
    base ln_on_rs15   never / never   | 0 / 0 | 0 / 0
    v1 8 epochs       545k / 592k     | 0 / 0 | 0.22 / 0.22   greedy clears 1-1 both seeds
    v2 gamma 0.9      901k / 771k     | 0 / 0 | 0.16 / 0.002
    v3 eps->0.05/300k 671k / 160k     | 0 / 0 | 0.30 / 0.44   greedy clears 1-1 seed 1
    plain DDQN        152k / 105k     | 0.79 / 0.78 | 0.81 / 0.78
  Eval, mean max_x +- std (completion), 20 episodes, eps 0.05:
    3-1: DDQN 660.6+-345.5 (0), 525.5+-385.1 (0); DDQN+EG 481.6+-197.5 (0), 450.9+-136.6 (0)
    1-1: DDQN 1725.6 (0.30), 2745.7 (0.60);       DDQN+EG 2458.6 (0.50), 1938.5 (0.30)
  Early stall kills (<= 15 agent steps): DDQN+EG 1.47% / 2.18%; plain DDQN 0.04% / 0.04%
  Explore-Go phase share of the counted budget: 18.3% / 18.4%
  Measured steps/s (V100): DDQN 131/128; DDQN+EG 132/128; PQN 2-epoch 1,085-1,402; PQN 8-epoch 606/986
  B* at P=6, H=48 (slowest run per kind): PQN 11.97M (10M sweep, 28.3 h); DRND 11.61M (estimate);
    Explore-Go 4.93M (2M sweep, 14.5 h). Full P x H grid in SUMMARY.md section 4.
  Figures: results/smoke/pqn_diag_{max_x_vs_ddqn,q_abs_max,td_loss_grad_norm}.png, eval_validation.png

Expected vs. observed:
  PQN criterion: NO variant closes the gap (both readings of the DDQN share).
  Explore-Go criterion: NOT SEPARABLE at 2 seeds (lower EG 450.9 < higher DDQN 660.6).
  Predictions (06a): "v1 closes most of the gap, v2/v3 less" -> wrong (v1 does not; v3 >= v1).
  "EG higher on 3-1 by less than the seed gap" -> wrong direction (EG lower on both seeds).

Surprises / risks:
  - Every measured speed is below the step-02b model (DDQN 128 vs 156, PQN 1,085 vs 1,792, EG 128 vs
    188), so the affordable budgets dropped (PQN 15.3M -> 12.0M, Explore-Go 6.8M -> 4.9M at P=6, H=48).
  - Explore-Go's modelled 1.2x speed-up from cheap phase steps did not appear (132/128 = DDQN's speed).
  - v2's max|Q| sits at its own bound r_max/(1-gamma) = 120 for most of training.
  - v1 seed 1 ran at 606 steps/s on a node shared with a DDQN-family task (986 on its own node).
  - The 03b clear-share figure had the same last-window artifact; it is redrawn.

Questions for Omar:
  1. For PQN, run v1 + v3 combined (8 epochs and eps 1.0 -> 0.05 over 300k) as one more diagnostic
     before choosing, or treat the 06b results as enough?

Suggested next step: Omar chooses the paper and B from SUMMARY.md section 5.

Walkthrough:             docs/walkthroughs/step06b.md

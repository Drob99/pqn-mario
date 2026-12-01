STATUS REPORT — step08a
Goal of this step:
  Record the group decision (PQN; cand5m labels final). Apply the amended ablation criterion (22e0d06)
  to the finished cand5m PQN runs (56840622), before DDQN (56840882) finishes. Secondary table; one plot.

What I built:
  PROJECT_LOG.md               step08a entry: group decision (citing results/smoke/SUMMARY.md and the
                               07b update), final labels, verdict, secondary numbers, predictions
  scripts/analyse_cand5m.py    (84 lines) load finished runs, S, verdict, secondary table, S-per-100k plot;
                               re-runnable: DDQN rows appear once its runs reach 5M
  results/smoke/cand5m.md/.json, results/smoke/cand5m_ablation_S.png
  runs/cand5m_pqn/*/*/summary.json (6 files, tracked as for earlier runs)
  docs/walkthroughs/step08a.md

How I verified it (cn509-07-l, CPU):
  sacct -j 56840622 -> tasks 0-5 COMPLETED, exit 0:0; summary.json total_env_steps 5,000,192 in all 6,
    use_layernorm/seed as expected (ln_on 0-2, ln_off 0-2), git c60d378
  python scripts/analyse_cand5m.py -> exit 0; "not finished: cand5m_ddqn/0,1,2" (still running, as expected)
  guard events: episodes.csv count == summary.json count (assert) -> 0 in all 6
  awk on episodes.csv (independent of the script) -> S = 1.2404 1.2826 1.2706 | 0.8922 0.8616 0.8323 (identical)
  plot opened and checked
  git diff --stat 83456df -- starter/  -> empty

Results / measurements (seeds 0 / 1 / 2):
  run     | S last 500k          | clear share last 500k | max abs Q raw (bound 3,200) | TD loss raw last 500k | median grad norm
  LN-on   | 1.240 / 1.283 / 1.271 | 0.945 / 0.925 / 0.935 | 1,361 / 1,437 / 1,416       | 525 / 644 / 603       | 9.6 / 10.3 / 10.1
  LN-off  | 0.892 / 0.862 / 0.832 | 0.804 / 0.856 / 0.759 | 1,465 / 1,420 / 1,465       | 743 / 634 / 836       | 30.7 / 31.2 / 30.2
  Guard events 0 / non-finite stops none, in all 6. Stages cleared per episode in the window: never > 2.
  Plot: results/smoke/cand5m_ablation_S.png

Expected vs. observed (verdicts):
  Amended criterion: (a) all 3 pairs: YES; (b) 0.4025 > 0.0599: YES  ->  VERDICT: "LN-on > LN-off".
  Prediction at step07c-amend ("LN-on > LN-off", ~55%): right.
  Prediction at step07c (1-1 share near a ceiling, (b) fails): wrong; LN-off stays ~0.8, and the
    superseded criterion would also have said "LN-on > LN-off" (0.129 > 0.098).

Surprises / risks:
  - No run reached 1-3 in the window; S is in effect "clears 1-1 + clears 1-2". LN-on's lead is mostly 1-2.
  - LN-on climbs again after ~3M (to ~1.25); LN-off is flat at ~0.85. The gap may still be growing at 5M.
  - max abs Q > 1,200 in all 6 runs, but below the 3,200 stage-bonus bound; the 1,200 bound is no longer meaningful.
  - Training episodes at eps 0.05 only; no greedy, 2-1 or verify.py numbers (by rule, at the end only).

Questions for Omar:
  1. "The memo": I cited results/smoke/SUMMARY.md (the 06b smoke-test memo). If the group memo is a
     different document, tell me where it is and I will fix the citation.

Suggested next step: when 56840882 finishes, re-run analyse_cand5m.py for baseline vs method.
Walkthrough:             docs/walkthroughs/step08a.md

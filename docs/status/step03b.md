```
STATUS REPORT — step03b
Goal of this step:
  Analyse the 6 PQN smoke runs (LayerNorm on/off x reward scale) against a pre-registered criterion,
  and compare with the DDQN reference (partial: still running). Record the DRND no-go conclusion.

What I built:
  scripts/analyse_pqn_smoke.py   reads updates.csv / episodes.csv (+ partial DDQN log), plots, end table,
                                 one greedy game per final checkpoint from 1-1 (guarded, unshaped); ~1 min, re-runnable
  results/smoke/pqn_q_abs_max.png, pqn_td_loss_grad_norm.png, pqn_max_x_vs_ddqn.png, pqn_smoke_table.md,
  results/smoke/pqn_smoke.md     table snapshot + hand-written answers (a)-(d)
  runs/pqn_smoke/*/*/summary.json   the 6 run summaries
  PROJECT_LOG.md                 DRND conclusion (+ Lemma 4.3 exact-repeat explanation), criterion (before
                                 plots, commit 72d52e7), results, claims vs. reality

How I verified it:
  Criterion committed (72d52e7) before the script existed.
  source scripts/env.sh && python scripts/analyse_pqn_smoke.py   (cn509-07-l, 1 min 8 s) -> table + 3 plots;
    re-run after a label fix -> same PQN numbers, DDQN advanced (386,606 -> 398,561 steps)
  Plots inspected. Greedy games: env HeldOutGuard(LifeInfo(make_env(start='1-1', shaped=False))); no 2-1 start.
  git diff --stat 83456df -- starter/  -> empty

Results / measurements (last 100k env steps of each run):
  run            mean max_x  1-1 clear share  max|Q| raw  TD loss raw  greedy (stages, max_x)
  ln_on_rs15/0   1668.2      0.0              715.0       471.66       0, 1790
  ln_on_rs15/1    810.3      0.0              589.2       141.79       0, 1125
  ln_off_rs15/0  1435.9      0.005            715.6       473.17       0, 1524
  ln_off_rs15/1  1075.5      0.0              579.6       427.57       0, 1649
  ln_on_rs1/0    1045.0      0.0              440.8       318.26       0, 1216
  ln_off_rs1/0    698.8      0.0              522.2       443.79       0, 722
  ddqn_ref/0     1618.8      0.793            -           -            1 (ends 1-2), 1345  [398,561 steps; 250k snapshot]
  First 1-1 clear: DDQN 151,894; PQN only ln_off_rs15/0 at 983,856.
  Grad norm before clip: ~1e3-1e4 at scale 1.0 (always clipped at 10), ~10-100 at 1/15.

Expected vs. observed:
  Criterion (i) (LN-off |Q| > 1,200 or TD loss growing): not met; all <= ~720, losses noisy but flat.
  Criterion (ii) (condition gap > seed gap): not met; LN-on vs LN-off means 1,239 vs 1,256 (gap 16) vs seed
  gaps 858 (on) and 360 (off). LN on/off do not differ visibly at 1M steps with 2 seeds.
  Prediction "LN-off: larger |Q| growth, worse max_x, no certain divergence": no divergence holds; the rest
  is not seen / not separable.

Surprises / risks:
  - PQN at Table-5 settings learns far less per env step than the starter DDQN (1 clear in 1M vs 79% of
    episodes by 400k). Untested hypotheses: 16x fewer gradient samples per env step, gamma 0.99 vs 0.9,
    epsilon 0.001 after 100k. PQN curves still rise at 1M.
  - Reward scale 1.0 makes every update hit the gradient clip.
  - max_x restarts per stage (StageTracker): use the 1-1 clear share alongside it.
  - DDQN reference still running (~130 steps/s on V100); re-run the script when it ends.

Questions for Omar:
  1. Before choosing the paper: test the gradient-samples hypothesis cheaply (e.g. PQN with more epochs/
     minibatches per rollout, or gamma 0.9), or treat "PQN behind DDQN per env step" as the finding?

Suggested next step: re-run analyse_pqn_smoke.py when 56792597 finishes, then decide paper and budget (S6).

Walkthrough:             docs/walkthroughs/step03b.md
Commit:                  the commit that adds this file. A file cannot contain its own commit's
                         hash, so look it up: git log -1 --format=%h -- docs/status/step03b.md
```

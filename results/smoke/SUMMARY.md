# Smoke-test summary (PLAN S6, step 06b)

This page collects what the smoke tests measured for the three candidate papers. It feeds the choice
of paper and budget. **It does not make the choice.**

Generated numbers come from:
- `scripts/analyse_overnight.py`, which writes `overnight.md` and `overnight.json`;
- `scripts/analyse_pqn_smoke.py`;
- the step-04 and step-05 result pages.

All overnight runs ran on V100-SXM2-32GB nodes and had 0 guard events (no episode entered 2-1). Each
run had 1M env steps; for Explore-Go these are counted steps, agent plus exploration.

Pre-registered criteria are in PROJECT_LOG step06b (commit c7ad9ce, written before this analysis):

| criterion | verdict |
|---|---|
| A PQN variant closes the gap to DDQN | **No variant passes, in either reading of the DDQN share.** No PQN run clears 1-1 between 300k and 400k env steps; DDQN's share there is 0.79 / 0.78. |
| Explore-Go shows a generalisation effect on V = 3-1 | **"Not separable at 2 seeds."** The lower DDQN+EG seed mean is 450.9, below the higher plain-DDQN seed mean of 660.6. Both EG seeds are below both DDQN seeds. |

---

## 1. PQN

**Smoke runs (step 03b, re-analysed with the finished DDQN reference).**
- LayerNorm on vs off cannot be told apart. No run diverges, and the max_x gap between conditions is
  16, against seed gaps of 360 and 858.
- At reward scale 1.0, every update is gradient-clipped.
- The finished DDQN reference (seed 0):
  - clears 1-1 in 81% of its last-100k episodes;
  - first clears it at 152k steps;
  - its greedy final policy clears 1-1.
- The six smoke PQN runs clear 1-1 once in total.

**Diagnostic (job 56801439).** Base = smoke config (LN on, reward scale 1/15); one change per variant.

| run | first 1-1 clear (env steps) | clear share 300k–400k | clear share, last 100k | mean max_x, last 100k | max \|Q\| raw, last 100k | greedy game from 1-1 |
|---|---|---|---|---|---|---|
| base (smoke ln_on_rs15) seed 0 / 1 | — / — | 0 / 0 | 0 / 0 | 1,668 / 810 | 715 / 589 | no clear / no clear |
| v1 reuse (8 epochs) seed 0 / 1 | 545k / 592k | 0 / 0 | 0.22 / 0.22 | 1,644 / 1,592 | 1,009 / 964 | **clears** / **clears** |
| v2 γ = 0.9 seed 0 / 1 | 901k / 771k | 0 / 0 | 0.16 / 0.002 | 2,037 / 740 | 424 / 373 | no clear / no clear |
| v3 ε → 0.05 over 300k seed 0 / 1 | 671k / **160k** | 0 / 0 | 0.30 / 0.44 | 1,509 / 1,488 | 854 / 905 | no clear / **clears** |
| plain DDQN seed 0 / 1 | 152k / 105k | 0.79 / 0.78 | 0.81 / 0.78 | 1,460 / 1,672 | — | clears / clears |

Figures, all on the same env-step axis:
- `pqn_diag_max_x_vs_ddqn.png`
- `pqn_diag_q_abs_max.png`
- `pqn_diag_td_loss_grad_norm.png`

Full table: `overnight.md`. The smoke-only figures are the `pqn_*.png` files without `_diag`.

**Measured answers**
- **Each of the three changes makes PQN start clearing 1-1 within 1M steps. The base never does.**
  - None comes close to DDQN by 400k steps.
  - Only v3 seed 1 clears before 500k.
  - By the end, v3 (ε floor 0.05, slow decay) is the best: 0.30 and 0.44 of episodes clear 1-1. v1
    reaches 0.22 and 0.22.
  - The prediction (PROJECT_LOG 06a) was "v1 closes most of the gap; v2 and v3 help less". It was
    **wrong**: v1 does not close the gap, and v3 is at least as good as v1.
- **Reading.** The base config decays ε to 0.001 within 100k steps, before the agent has seen a 1-1
  clear. More exploration (v3) or more gradient steps per sample (v1) both help.
  - Two seeds do not separate v1 from v3.
  - Whether v1 + v3 together close the gap is untested.
- **v2 (γ = 0.9).** max |Q| sits at ~120 for most of training. That is r_max/(1−γ) = 12/0.1 for this
  γ; the dotted bound lines in the plot are for γ = 0.99. It jumps only when stage bonuses appear
  near the end. v2 learns slowest of the three.
- **No variant exceeds the γ = 0.99 bound of 1,200.**
  - v1 reaches 1,009; v3 reaches 905.
  - v3's raw TD loss (~1,300) is about 3× the base's. A likely reason, not checked: more 1-1 clears,
    so more +500 stage-bonus targets in its data.
- **Speed.**
  - Table-5 schedule (2 epochs): 1,085–1,402 steps/s on V100 (10 runs).
  - v1 (8 epochs): 606 and 986 steps/s. The 606 run shared node gpu212-10 with a DDQN-family task.

## 2. DRND (step 04, unchanged)

**Measured answers**
- The bonus does shrink with visit count. Spearman correlation goes from −0.35 to −0.47 for DRND and
  from −0.37 to −0.51 for RND; RND's is slightly stronger at every checkpoint.
- DRND's distinctive term b2 does not track 1/√n. Its slope is −0.02 (n ≥ 100), against −0.5
  predicted by Lemma 4.3.
  - The lemma assumes exact repeated states.
  - Mario frames in a bin are many distinct frames, and the predictor generalises across them.
- The normalised bonus is ~0.02 per step, against a mean extrinsic reward of ~10.5 per step: about
  0.2% of the signal at the paper's coefficients.

**Conclusion (Omar, step04).** No evidence of DRND's mechanism in Mario at smoke-test scale (1 seed,
100k steps, 64-px bins). Part B (training with the bonus) was not run.

**Cost.**
- DRND was never trained, so its speed is the step-02b model (1,540 steps/s) scaled by PQN's
  measured/modelled ratio: 933 steps/s.
- Both are dominated by the 16-env emulator. This is an estimate, not a measurement.

## 3. Explore-Go

**Precondition (step 05, random agent).**
- The phase spreads start x from 40 to ~720 within 1-1.
- It costs 36% of env steps at K = 136 for a random agent.

**Training (job 56801440):** DDQN + Explore-Go, uniform random phase, K = 136.
- The phase took **18.3% and 18.4%** of the counted budget (182,514 and 183,869 of 1M steps). That is
  half the random-agent cost, because the agent's episodes grow longer.
- 807 and 833 phases were discarded, mostly because of a lost life: 675 + 132 stall kills, and
  693 + 140.

**Evaluation (job 56801441):** 20 episodes at ε = 0.05, one stage, unshaped. Figure:
`eval_validation.png`.

| checkpoint | 3-1 mean max_x ± std (min–max) | 3-1 completion | 1-1 mean max_x ± std | 1-1 completion |
|---|---|---|---|---|
| DDQN seed 0 | 660.6 ± 345.5 (360–1,493) | 0.00 | 1,725.6 ± 1,032.5 | 0.30 |
| DDQN seed 1 | 525.5 ± 385.1 (343–2,098) | 0.00 | 2,745.7 ± 550.9 | 0.60 |
| DDQN+EG seed 0 | 481.6 ± 197.5 (350–1,252) | 0.00 | 2,458.6 ± 761.7 | 0.50 |
| DDQN+EG seed 1 | 450.9 ± 136.6 (351–911) | 0.00 | 1,938.5 ± 1,017.0 | 0.30 |

**Measured answers**
- **3-1 (unreachable in training).** No checkpoint completes it.
  - The commonest end point is x ≈ 340–420, ~300–380 pixels into the stage: 9, 14, 14 and 16 of 20
    episodes for DDQN 0, DDQN 1, EG 0 and EG 1.
  - EG's lower mean comes from fewer episodes getting past that point.
  - Explore-Go is **lower**, not higher. Its seed means are 482 and 451, against 661 and 526.
  - The pre-registered verdict is "not separable at 2 seeds". The direction is against the
    prediction, which expected a small advantage.
  - Within-seed spread (std 137–385) is as large as the differences.
- **1-1 (training stage).** EG seeds 0.50 and 0.30 vs DDQN seeds 0.30 and 0.60 completion; again not
  separable.
- **Stall-counter artifact (06a).** The shaped env's stall counter keeps running through the phase.
  - Share of agent episodes ended by a stall kill within their first 15 agent steps: **1.47% and
    2.18%** (34 of 2,315; 52 of 2,381).
  - For plain DDQN it is 0.04% (1 of ~2,550 per seed).
  - Small, but it is a cost the method pays here and the baseline does not.
- **Speed.** DDQN+EG ran at 132 and 128 counted steps/s, the same as plain DDQN (131, 128). The
  modelled 1.2× speed-up from cheap phase steps did not appear.

---

## 4. Cost recomputed from measured speeds

**Method.**
- Inputs are the step-02b schedule and code (`cost_model.largest_budget` / `makespan_h`). The
  baseline and each method use the **slowest** measured run of their kind, because a job batch lasts
  as long as its slowest run.
- The schedule is 15 runs: 3 DDQN baselines plus 12 runs costed like the method. Queue wait is 0.5 h
  per batch, and makespan must be ≤ 0.7 H.

**Measured speeds**
- DDQN baseline: 128.0 steps/s (runs: 131.3, 128.0; modelled 156).
- PQN: 1,085 steps/s (10 runs: 1,085–1,402; modelled 1,792).
- DDQN+EG: 128.1 counted steps/s (modelled 188).

Exact B* in millions of env steps per run, by parallel jobs P and hours H:

| paper (steps/s used) | P=3 H=24 | P=3 H=48 | P=3 H=72 | P=6 H=24 | **P=6 H=48** | P=6 H=72 | P=12 H=24 | P=12 H=48 | P=12 H=72 |
|---|---|---|---|---|---|---|---|---|---|
| PQN, 2 epochs (1,085) | 4.48 | 9.74 | 15.00 | 5.70 | **11.97** | 18.23 | 6.51 | 13.44 | 20.36 |
| PQN, 8 epochs (606) | 3.57 | 7.77 | 11.96 | 4.96 | **10.40** | 15.84 | 6.01 | 12.40 | 18.79 |
| DRND (933, estimated) | 4.25 | 9.25 | 14.25 | 5.53 | **11.61** | 17.68 | 6.40 | 13.21 | 20.02 |
| DDQN + Explore-Go (128, counted) | 1.32 | 2.87 | 4.42 | 2.35 | **4.93** | 7.51 | 3.64 | 7.51 | 11.39 |

**Reading.**
- For PQN and DRND, the three DDQN baseline runs set the budget. At B = 10M each takes 21.7 h.
- Explore-Go's twelve runs all cost as much as a DDQN run, so its B is less than half.
- Compared with step 02b, B* at P = 6, H = 48 drops:
  - PQN: from 15.3M to 12.0M;
  - Explore-Go: from 6.8M to 4.9M.

## 5. Decision table (P = 6, H = 48; no choice made here)

| paper | central effect visible? | largest B (sweep / exact) and makespan | clarity of the ablation signal | implementation risk | NOT tested, and why |
|---|---|---|---|---|---|
| **PQN** | **Unclear.** The LN ablation shows no difference: LN-off never diverged in 1M steps (03b). The method learns, but far slower than DDQN per env step. Data reuse (v1) and a slower ε schedule (v3) each fix part of that, and neither closes the gap (06b criterion). | 10M / 11.97M; makespan 28.3 h at 10M | **Low for LN on/off** at this scale (no divergence to prevent). Clearer for the knobs that matter here, ε schedule and epochs: base 0% vs 22–44% end-of-run clears. | **Low.** Code is written and tested, and 12 runs completed. The risk is the result: PQN may stay behind DDQN at equal env steps. | v1 + v3 combined (one change per variant by design); > 1M steps; ≥ 3 seeds; He init (deviation kept); 128 envs (fixed at 16). |
| **DRND** | **No.** b2 does not follow 1/√n (slope −0.02 vs −0.5). RND correlates with counts at least as well as DRND. The bonus is ~0.2% of the extrinsic reward. | 10M / 11.61M (speed estimated, not measured); makespan 29.2 h at 10M | **Expected low.** With a bonus this small vs the extrinsic reward, DRND vs RND vs none would likely be indistinguishable at the paper's coefficients. | **High.** No PPO agent exists yet; only the bonus module (`src/drnd.py`) is written. A PPO + DRND learner would be new code, and DDQN would be a second algorithm family. | Part B (training with the bonus) was not run (Omar, step 04); no training speed was measured; one seed, 100k steps, 64-px bins. |
| **Explore-Go** | **No** at 1M steps and 2 seeds. On V = 3-1 both EG seeds are below both DDQN seeds (451 / 482 vs 526 / 661); "not separable". No checkpoint completes 3-1. | 2M / 4.93M; makespan 14.5 h at 2M (5M does not fit) | **Low.** The ablation (K = 0) is plain DDQN. Within-seed std on 3-1 (137–385) is as large as any gap between conditions. | **Low.** The wrapper is done and ran 1M steps twice. Known artifact: early stall kills, 1.5–2.2% of episodes. | The paper's DQN pure-exploration policy (argmax of an intrinsic head, F.2), because it needs an intrinsic-reward head; other K; other validation stages; ≥ 3 seeds; budgets > 1M. |

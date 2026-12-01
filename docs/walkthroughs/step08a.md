# Step 08a: the LayerNorm ablation verdict on the final 5M PQN runs

## Big picture

The group chose PQN on 1 Dec 2026. That fixes the meaning of the three cand5m experiments:

| role | experiment |
|---|---|
| baseline | `cand5m_ddqn` |
| method | `cand5m_pqn/ln_on` |
| ablation | `cand5m_pqn/ln_off` |

The PQN array finished long before the DDQN one (about 1.5 h against about 11 h), so the ablation
can be judged now. The rule was fixed before any of these logs was opened (22e0d06, step07c-amend).
This step only applies it. The DDQN comparison comes once 56840882 finishes, by re-running the same
script.

**Why the ablation matters.** The PQN paper's claim is that LayerNorm is what makes Q-learning
without a target network work (its Theorem 2). Removing LN and keeping everything else the same is
the most direct test of that claim on Mario.

## `scripts/analyse_cand5m.py`, top to bottom

- **Constants.**
  - `TOTAL`, `LAST`, `WINDOW`: 5M, 500k, 100k, from the pre-registration.
  - `RUNS`: the role → folder map that the group fixed.
- **`load(path)`.**
  - Returns a run only once its `summary.json` exists with ≥ 5M env steps.
  - `train_pqn` and the DDQN wrapper write summary.json at the very end, so a run still in progress
    is skipped rather than half-counted.
  - That is what makes the script safe to re-run while the DDQN jobs are going.
  - DDQN has no `updates.csv`, so its Q / TD / grad cells stay blank.
- **`per_window`.** Averages any per-episode value over episodes ending in 100k windows.
  - The last PQN rollout overshoots 5M by up to 192 steps; those episodes go into the last window,
    not a 51st almost-empty one.
  - It is used for the plot and for the secondary clear share (mean of the last five windows, as the
    old criterion defined it).
- **`facts`.**
  - **S** follows the amended text exactly. It is one mean over all episodes whose end step lies in
    (E − 500k, E], where E is the run's last logged episode end. It is not a mean of window means.
  - **Guard events** are counted from the `end` column of episodes.csv. An `assert` checks that the
    count matches summary.json, so two independent records must agree.
  - **TD loss.** The logged loss is in scaled reward units squared, so raw = logged / scale². The
    scale is 1/15, so the factor is ×225.
- **`verdict`.** The rule, literally:
  - (a) LN-on beats LN-off in every seed pair;
  - (b) mean(on) − mean(off) > the larger of the two max − min spreads.

  It works on unrounded S; rounding happens only in the printed table (`cell`).
- **`main`.**
  - Writes `results/smoke/cand5m.md` (table, seeds side by side) and `cand5m.json` (all numbers).
  - Draws `cand5m_ablation_S.png`: S per 100k window. The colour is the condition; the line style is
    the seed (solid, dashed, dotted = 0, 1, 2). The grey band is the window the criterion uses.

## How to read the result

- **Verdict.** S is 1.24–1.28 with LN against 0.83–0.89 without. The gap (0.40) is about 7× the
  larger seed spread (0.06). So: **"LN-on > LN-off"**.
- **What S counts.**
  - No episode in the window cleared more than 2 stages. So S ≈ (share clearing 1-1) +
    (share also clearing 1-2).
  - LN-on's lead comes mostly from 1-2: 30–36% of its episodes clear 1-2, against 0.5–9% for LN-off.
- **Shape of the curves.**
  - Both conditions plateau from about 2M; LN-on is above LN-off throughout.
  - From about 3M, LN-on starts clearing 1-2 and climbs again. LN-off does not.
- **Stability.**
  - No run diverged. Max |Q| is 1,360–1,470 raw in all runs, below the 3,200 bound that includes the
    stage bonuses.
  - LN-off's pre-clip gradient norms are 3× larger (median about 31 vs about 10). Clipping at 10 is
    active in 99.4–99.9% of LN-off updates and in 48–51% of LN-on updates (counted from updates.csv).
  - That fits 07b, where clipping changed nothing visible: the LN effect here is on learning speed and
    progress, not on blow-ups.
- **What this is not.** These are training episodes at ε = 0.05, started at 1-1. They are not
  greedy play, not 2-1, and not the baseline comparison.

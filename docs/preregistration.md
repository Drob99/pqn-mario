# Pre-registration (step 09): submission rule, variations and held-out protocol

This file fixes every remaining rule **before** the results it governs exist. It was committed:
- before any variation-2 run was started;
- before any 2-1 or `verify.py` number exists on a trained candidate checkpoint (see the check
  below).

Changing any rule here after its result exists must be logged in PROJECT_LOG.md as a deviation,
with the reason. The condition ids are those in `docs/conditions.md`.

**Definitions.**
- S (step 08a; `scripts/analyse_cand5m.py`): for one run, S is the mean of `stages_cleared` over all
  training episodes in its `episodes.csv` whose end env step lies in (E − 500k, E]. E is the run's
  last logged env step. Training episodes run at ε = 0.05 and start at 1-1.
- S̄ is the mean of S over seeds 0, 1 and 2.

## Check: no held-out number exists yet (2026-12-01, ~18:05)

What I searched, and what I found:

| where | what was searched | found |
|---|---|---|
| `results/` and `runs/` (`.json`, `.md`, `.txt`, `.out`, `.csv`) | any 2-1 evaluation (`'2-1'`, `start='2-1'`, "stage 2-1") | none |
| every `runs/**/episodes.csv`, including the live runs | any episode whose furthest stage is outside world 1 | none |
| every `runs/**/summary.json` | 2-1 guard events | 0 in all 38 |
| `results/smoke/eval_validation.json` (step 06a) | stages evaluated | `3-1` and `1-1` only, not 2-1 |
| the repo, `.out` logs and `share/` | `verify.py` outputs ("STAGES CLEARED") | `starter/pretrained.pt` (step 00: 2 stages) and the four 1M smoke models (step 07: 1–2 stages) |

- `verify.py` plays from 1-1 and reaches 2-1 only after clearing 1-4, so none of the `verify.py`
  games above reached 2-1.
- None of those checkpoints is a candidate here: none comes from `cand5m_*`, `var_*` or variation 2.
- **No 2-1 or `verify.py` number exists for any checkpoint governed by this file.**

## (a) Submission rule

- **The rule.**
  - Submit the final (5M env-step) checkpoint of condition `pqn`, from the seed with the highest S.
  - Ties go to the lowest seed.
  - Only training data is used; 2-1 and `verify.py` are never used.
- **Applied to the step-08a numbers.**
  - S(`pqn`) = 1.2404 / **1.2826** / 1.2706 for seeds 0 / 1 / 2. There is no tie.
  - So the rule selects **seed 1**: `runs/cand5m_pqn/ln_on/1/checkpoints/final.pt`. It has the same
    weights as `step_05000192.pt` (checked).
- This becomes `submission/final.pt` when the submission is fixed.
- **Why it cannot overfit the held-out level.** The choice depends only on 1-1 training episodes,
  and it is fixed now, before any 2-1 number exists.

## (b) Variation 1: `pqn` (λ = 0.65) vs `pqn_lambda0` (λ = 0)

- **The criterion** is the step-08a rule. It was fixed for the ablation at commit **f3a7998**
  (step07c-amend) and pre-registered for this variation at commit 4149a91 (step 08c), before
  job 56868178 was submitted. It is unchanged here.
  - (a) S(`pqn`, s) > S(`pqn_lambda0`, s) for all three seed pairs s = 0, 1, 2; AND
  - (b) S̄(`pqn`) − S̄(`pqn_lambda0`) > max(spread_pqn, spread_lambda0), where spread = max − min of
    the three S values within a condition.
  - **Verdict:** "λ 0.65 > λ 0" if both hold. Otherwise "λ 0.65 not shown better than λ 0".
- **Prediction:** `pqn` > `pqn_lambda0`. PQN §5.5, Fig. 6c: λ = 0.65 beats λ = 0 "by a significant
  margin" on Atari-10.
- **Status at the time of this commit:** job 56868178 was still running. No var_lambda result has
  been looked at, and the criterion was fixed at f3a7998, before step 08c started.

## (c) Variation 2: where LayerNorm goes

- **Arms.** `pqn_ln_dense` (LN only after the 512-unit dense layer), and optionally `pqn_ln_conv`
  (LN only after the convs).
  - Each has 3 seeds at 5M env steps.
  - Each differs from `pqn` only in LN placement.
- **Primary measure: the gap fraction.**

  f = (S̄_arm − S̄_pqn_noln) / (S̄_pqn − S̄_pqn_noln), with every S̄ a mean over the 3 seeds.

  It says what fraction of the LayerNorm gain (all-LN `pqn` vs no-LN `pqn_noln`) the arm recovers.

  | f | verdict |
  |---|---|
  | f ≥ 0.75 | "LN on this part delivers most of the gain" |
  | 0.25 < f < 0.75 | "partial" |
  | f ≤ 0.25 | "does not deliver the gain" |

- **With the step-08a values** (computed from `results/smoke/cand5m.json` before any arm has run):
  - S̄_pqn = 1.2646 and S̄_pqn_noln = 0.8620, so the denominator is 0.4025;
  - f ≥ 0.75 ⇔ S̄_arm ≥ 1.1639;
  - f ≤ 0.25 ⇔ S̄_arm ≤ 0.9627.
- **Also reported:** the step-08a criterion (a)/(b) for `pqn_ln_dense` vs `pqn_noln`. That is:
  - S higher for `pqn_ln_dense` in all 3 seed pairs; AND
  - the difference of means > the larger within-condition max − min spread.
- **Prediction (PQN §3.2):** f ≥ 0.75 for `pqn_ln_dense`, and f ≤ 0.25 for `pqn_ln_conv` if it is
  run. Quote: "only the final layer weights affect the stability of TD with wide LayerNorm neural
  networks"; Eq. 5 has LN only on the last hidden layer.

## (d) Held-out protocol

- **What 2-1 is.** 2-1 is our own held-out proxy. No training run ever entered it (2-1 guard,
  0 events), and nothing was tuned on it. The course grades on a level that is unseen to us too.
- **Environment.** Stage 2-1:
  - `make_env(start='2-1', one_stage=True, shaped=False)` and `run_game(env, policy, actions)`, both
    from `starter/mario_env.py`;
  - greedy policy (argmax Q, previous action as input, reset to NOOP at episode start);
  - one episode ends when the stage is cleared or a life is lost.
- **K = 10 episodes per checkpoint.**
  - Episode 0 starts with no no-ops. That is what a deterministic grader sees.
  - Episode i = 1..9 starts with n_i NOOP actions, then the policy acts.
  - n_i = `int(np.random.default_rng(1000 + i).integers(1, 31))`, i.e. Uniform{1..30} with numpy
    seed 1000 + i. They are the same for every checkpoint:

    | i | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
    |---|---|---|---|---|---|---|---|---|---|
    | n_i | 28 | 19 | 9 | 22 | 13 | 16 | 2 | 11 | 22 |

  - NOOP is action index 0 in every checkpoint's stored action list (`['NOOP']`, checked on
    `cand5m_pqn/ln_on/0/final.pt`). The harness asserts this for each checkpoint it loads.
- **Metrics per episode.** `max_x` (StageTracker) and completion = `stages_cleared ≥ 1`.
- **Checkpoints.**
  - Every saved checkpoint of `pqn` and `ddqn` (for the §4 curves).
  - Only the final checkpoint of `pqn_noln`, `pqn_lambda0`, `pqn_ln_dense` and `pqn_ln_conv`.
- **Reference policy.** Uniformly random over the 8 actions, K = 10 episodes with the same n_i.
  Episode i's actions are drawn with `np.random.default_rng(2000 + i)`. (This seed is fixed here so
  the reference is reproducible.)
- **Aggregation.**
  - For each checkpoint, a per-seed mean over the K episodes.
  - Reported as the mean ± std over the 3 seeds of those per-seed means (std with ddof = 1, stated
    in every table).
  - The completion rate is aggregated the same way.
- **Who and when.** Muhammet runs it **once**, after Omar posts "submission fixed at <hash>". Its
  numbers are reported and never used to choose anything.

## (e) `verify.py`

`starter/verify.py` is run once on `submission/final.pt`, by Muhammet, after rule (a) is applied.
The output is saved verbatim (`results/heldout/verify_submission.txt`). It is never used to choose
anything. `verify.py` plays from 1-1 and continues into 2-1 for a model that clears 1-4.

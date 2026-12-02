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

---

# Extension (step 09b): Selim's Experiments B and C

Sections f–j were added in step 09b. §a–§e above are unchanged.
- Experiment A (LayerNorm placement) is §c; it runs after Selim's PR.
- Experiment B is the λ sweep (§f). Abdou runs it from his account.
- Experiment C is the number of update epochs (§g). Omar runs it.

These sections were committed before any of their runs started. S, S̄, seed pairing and "the 08a
criterion" are as defined above.

**The 08a criterion, two-sided form, for a condition X vs `pqn`:**
- **"X beats `pqn`"** if:
  - (a) S(X, s) > S(`pqn`, s) for all three seeds s; AND
  - (b) S̄(X) − S̄(`pqn`) > max(spread_X, spread_pqn), where spread = max − min of the three S values.
- **"`pqn` beats X"** is the same with the roles swapped.
- **Otherwise:** "no difference by our criterion".

At most one of the two can hold.

## (f) Experiment B: λ sweep

- **Conditions.** Only `lam` changes from `pqn`.

  | condition | λ |
  |---|---|
  | `pqn_lambda0` (existing, step 08c) | 0 |
  | `pqn_lambda035` | 0.35 |
  | `pqn_lambda050` | 0.5 |
  | `pqn` (method) | 0.65 |
  | `pqn_lambda090` | 0.9 |
  | `pqn_lambda100` | 1 |

- **Note on λ = 1.** It is not the full Monte-Carlo episode return. Each rollout is 32 steps per env,
  and the recursion bootstraps from max Q at the rollout end (and after a 2-1-guard truncation). So
  λ = 1 gives a 32-step-truncated return, bootstrapped at step 32.
- **Paper claim** (PQN §5.5, Fig. 6c): λ = 0.65 is best, "by a significant margin" over λ = 0.
- **Test.** Each λ ∈ {0, 0.35, 0.5, 0.9, 1} vs `pqn`, with the two-sided 08a criterion. The
  verdicts are:
  - "λ=X beats 0.65";
  - "0.65 beats λ=X";
  - "no difference by our criterion".

  For λ = 0 this is the same rule as §b, so the two verdicts cannot disagree: "0.65 beats λ=0" here
  ⇔ "λ 0.65 > λ 0" there.
- **Descriptive only (no verdict):** the λ with the highest S̄ across the six values.
- **Prediction:** no λ beats 0.65; 0.65 beats λ = 0 and λ = 1. The other comparisons are not
  predicted.
- **Caveat.** These are five tests with 3 seeds each and no multiple-comparison correction. Every
  verdict is reported, including the ones that go against the prediction.

## (g) Experiment C: number of update epochs

- **Conditions.** Only `num_epochs` changes from `pqn`:
  - `pqn_epochs2` (E = 2, PQN Table 5's value);
  - `pqn_epochs4` (E = 4);
  - `pqn` (E = 8, the method).
- **Unchanged:** 4 minibatches of 128, rollout 16 envs × 32 steps, lr 2.5e-4, the ε schedule (1.0 →
  0.05 over 300k env steps) and the 5M env-step budget.
  - So E sets the number of optimizer steps per rollout: 4E (8 / 16 / 32, checked in step 09b).
  - It also sets the number of times each transition is reused: E.
- **Primary test (per env step):** `pqn_epochs2` vs `pqn` and `pqn_epochs4` vs `pqn`, with the
  two-sided 08a criterion. Verdicts: "E=X beats E=8", "E=8 beats E=X", "no difference by our
  criterion".
- **Prediction:**
  - "E=8 beats E=2". We observed this at 1M (step 06b: 8 epochs, v1, helped). Here it is tested at
    the matched 5M budget with the same ε schedule.
  - E = 4 lies in between: S̄(E=2) < S̄(E=4) < S̄(E=8). That is descriptive; no criterion verdict is
    predicted for E = 4.
- **Secondary, descriptive only (no verdict).** S plotted against:
  - **Wall-clock hours.** From `updates.csv` (`steps_per_s`) and `summary.json` (`wall_clock_s`).
    Speeds depend on the node, so the node and GPU type are reported next to each curve.
  - **Optimizer updates** = (env steps / 512) × 4E.

  These two curves show whether extra reuse is worth its compute. They do not change the verdict.

## (h) Experiment A diagnostics

- **What.** The per-layer mean activation norm *before* normalisation, on one fixed batch of
  observations.
  - Computed from the final checkpoint of each condition in the LN-placement 2 × 2: `pqn`,
    `pqn_noln`, `pqn_ln_dense`, `pqn_ln_conv`.
  - Script: `scripts/activation_norms.py` (Selim), run in step 12.
- **Descriptive only.** It explains the §c verdict; it never changes it.
- The fixed batch must come from training levels (1-1), never 2-1.

## (i) Priority if compute or time runs short

This is fixed now, so dropping a run later is not a choice made after seeing results.

| tier | conditions |
|---|---|
| 1 | `pqn_ln_dense`, `pqn_lambda100`, `pqn_epochs2` |
| 2 | `pqn_lambda090`, `pqn_lambda035`, `pqn_epochs4`, `pqn_ln_conv` |
| 3 | `pqn_lambda050` |

- Within an experiment, runs are launched in this order (the sbatch task order follows it).
- **Every run that starts is reported**, whether it finishes or not. An unfinished run is reported
  with the env steps it reached, and it gets no verdict.
- **Accounts.** B runs from Abdou's account; its run paths are in his clone
  (`runs/var_lambda/lam<value>/<seed>/`). If his account cannot finish them by Wed 2 Dec 16:00,
  Omar runs the end of the list (in §i order) from his account.

## (j) Held-out for the new conditions

- Only the final checkpoint of every new condition is evaluated: `pqn_lambda035`, `pqn_lambda050`,
  `pqn_lambda090`, `pqn_lambda100`, `pqn_epochs2` and `pqn_epochs4`.
- The protocol is §d exactly: 2-1, K = 10, the same n_i, metrics and aggregation.
- It runs once, by Muhammet, after the submission is fixed. It is never used to choose anything.

# Extension (step 11c, 2026-12-02 ~17:45, before any ddqn_g099 run)

§a–§j above are unchanged.

## (k) Supplementary baseline `ddqn_g099` (discount fairness check)

- **Why (Omar, 2 Dec 17:40).** PQN uses γ = 0.99. The official baseline `ddqn` (`cand5m_ddqn`) uses the
  starter's γ = 0.9. So a PQN–DDQN gap could come from the discount, not from the method. `ddqn_g099`
  isolates γ.
- **The official baseline stays `ddqn`** (starter config, γ = 0.9). `ddqn_g099` is always shown *next to*
  it, never instead of it.
- **Config.** `ddqn_g099` = `cand5m_ddqn` with `gamma = 0.99` only. Every other value is identical:
  - starter `train_agent` unchanged; `train.CONFIG` with eps_start 1.0;
  - 5M env steps, 1 env, 2-1 guard, starter evaluation off, snapshot every 250k;
  - seeds 0, 1, 2.

  It goes through the same mechanism (`scripts/ddqn_ref.py`, `dataclasses.replace(train.CONFIG, ...)`), and
  a test checks that the config differs from `cand5m_ddqn`'s in `gamma` only.
  Path: `runs/ddqn_g099/<seed>/`.
- **Reported, descriptive only, no verdict:**
  - per seed, S and the 1-1 clear share over the last 500k env steps (08a definitions,
    `scripts/analyse_cand5m.py`);
  - held-out 2-1 on the **final** checkpoint, with the protocol of §d / §j (K = 10, same n_i, metrics and
    aggregation). It runs once, with the other held-out evaluations, and is never used to choose anything.
- **Prediction.** PQN's S stays above `ddqn_g099`'s (compared as means over the 3 seeds, as everywhere
  else).
  - If `ddqn_g099` ≥ PQN, §4 of the report must say that the gap to the official baseline was a γ effect,
    not a method effect.
- **If a run does not finish** (walltime or failure), it is reported with the env steps it reached (§i
  rule), and no S is computed from a partial run.

STATUS REPORT — step11i
Goal of this step:
  Write scripts/analyze_conditions.py: the official export -> results/analysis/criteria.csv, implementing
  docs/preregistration.md exactly. Test it now (synthetic + dry run + cross-checks); commit NO criteria.csv (12b).
  Check for Abdou's new push first.

What I built:
  scripts/analyze_conditions.py       pre-registered comparisons -> criteria.csv (S via analyse_cand5m.facts, imported)
  tests/test_analyze_conditions.py    synthetic exports with hand-computed answers -> ANALYZE_CONDITIONS_TESTS_OK
  PR #10 (omar/analyze-conditions, 638d6b9, review requested from AbdouBRGit) -> merged 57b40e3
  docs/walkthroughs/step11i.md, PROJECT_LOG.md (step11i), this report

How I verified it:
  0a. No new Abdou push on GitHub: abdou/lambda-sweep still ffc526a (2026-12-02 10:14, Abdou Ben Romdhane
      "Record Abdou KW lambda sweep results and verdicts"); abdou/analysis still 0efdb4a; no Abdou PR.
      abdou/lambda-sweep vs main: 36 run files at official paths (runs/ + results/data/var_lambda/), plus
      results/analysis/lambda_sweep_{scores,verdicts}.csv, scripts/analyse_lambda_sweep.py, export_data.py (M),
      2 workstation shell scripts, slurm/lambda_sweep.sbatch, PROJECT_LOG.md and conditions.md (M).
      This is not the results/replication/abdou/** shape, so nothing to merge; he was not asked again.
      New since 11h, not in scope: PR #8 ans/claims-answers, PR #9 ans/final-figures (ans-04a).
  0b. On main: docs/preregistration.md, docs/conditions.md, scripts/analyse_cand5m.py present.
      results/data 3/3 seeds: cand5m_pqn/ln_on, ln_off, cand5m_ddqn, var_lambda/lam0, 035, 050, 090, 100,
      var_epochs/e2, e4 (summaries tracked under runs/). Pending: var_lnplace/ln_dense, ln_conv, ddqn_g099.
  0c. No analyze_conditions* on any of 13 remote branches (searched before and after writing).
  1. Comparisons (from the file; the handoff's "§b = LN ablation, (b) > 0.0599" is §b = Variation 1, and
     (b) = S̄ diff > max(spread_arm, spread_ref); 0.0599 is its value for pqn vs pqn_noln):
     | comparison          | section            | arm            | reference  | criterion             | threshold / verdicts |
     | ablation_ln         | 08a, f3a7998       | pqn            | pqn_noln   | 08a one-sided         | (a) 3/3 pairs, (b) > larger spread |
     | var1_lambda         | §b                 | pqn            | pqn_lambda0| 08a one-sided         | same |
     | var2_gap_ln_dense   | §c                 | pqn_ln_dense   | pqn_noln   | f (denominator pqn)   | f >= 0.75 / (0.25, 0.75) / f <= 0.25 |
     | var2_gap_ln_conv    | §c                 | pqn_ln_conv    | pqn_noln   | f                     | same |
     | var2_08a_ln_dense   | §c (also reported) | pqn_ln_dense   | pqn_noln   | 08a one-sided         | same as 08a |
     | expB_lambda{0,035,050,090,100} | §f      | pqn_lambda*    | pqn        | 08a two-sided         | "λ=X beats 0.65" / "0.65 beats λ=X" / "no difference" |
     | expC_epochs{2,4}    | §g                 | pqn_epochs*    | pqn        | 08a two-sided         | "E=X beats E=8" / "E=8 beats E=X" / "no difference" |
     | suppl_ddqn_g099     | §k                 | ddqn_g099      | pqn        | descriptive           | no verdict |
     Pairs s with s (conditions.md "Seeds"); (a), (b) strict; f bounds inclusive. Nothing ambiguous on
     these points, so I did not stop.
  4. python tests/test_analyze_conditions.py -> 5/5 passed, ANALYZE_CONDITIONS_TESTS_OK.
     The cases: (a) without (b); f = 0.75 / 0.5 / 0.25; f undefined; missing condition -> data pending;
     unfinished run -> §i no verdict; two-sided.
     Negative check (exclusive f bounds swapped in) -> test_gap_fraction_boundaries fails.
  All 9 test files on the branch: PQN, VEC_ENV, ACTIVATION_NORMS, ANALYZE_CONDITIONS, DDQN_GAMMA,
     EVAL_HELDOUT, FIGURE, LN_PLACEMENT, UPDATE_COUNT OK.
  Merge: main 40e5c2f unchanged; merge-tree f09f9c6 == branch tree; merged pinned -> 57b40e3; main tree == f09f9c6.
  git diff --stat 0caf77d -- starter/ -> empty. No results/analysis/ in the repo (dry runs wrote to job tmp).

Results / measurements:
  5. Dry run, current results/data (CPU), python scripts/analyze_conditions.py --out <tmp>:
     | comparison        | S̄_arm  | S̄_ref  | mean_diff | pairs | (a)   | (b)   | f | verdict |
     | ablation_ln       | 1.2646 | 0.8620 | +0.4025   | 3 | True  | True  | - | LN-on > LN-off |
     | var1_lambda       | 1.2646 | 0.8676 | +0.3970   | 3 | True  | True  | - | λ 0.65 > λ 0 |
     | var2_gap_ln_dense | -      | 0.8620 | -         |   |       |       | - | data pending |
     | var2_gap_ln_conv  | -      | 0.8620 | -         |   |       |       | - | data pending |
     | var2_08a_ln_dense | -      | 0.8620 | -         |   |       |       | - | data pending |
     | expB_lambda0      | 0.8676 | 1.2646 | -0.3970   | 3 | True  | True  | - | 0.65 beats λ=0 |
     | expB_lambda035    | 0.9244 | 1.2646 | -0.3401   | 3 | True  | True  | - | 0.65 beats λ=0.35 |
     | expB_lambda050    | 1.1828 | 1.2646 | -0.0818   | 2 | False | False | - | no difference by our criterion |
     | expB_lambda090    | 1.1805 | 1.2646 | -0.0841   | 3 | True  | True  | - | 0.65 beats λ=0.9 |
     | expB_lambda100    | 0.5167 | 1.2646 | -0.7479   | 3 | True  | True  | - | 0.65 beats λ=1 |
     | expC_epochs2      | 1.2955 | 1.2646 | +0.0309   | 3 | True  | False | - | no difference by our criterion |
     | expC_epochs4      | 1.1881 | 1.2646 | -0.0765   | 3 | True  | False | - | no difference by our criterion |
     | suppl_ddqn_g099   | -      | 1.2646 | -         |   |       |       | - | data pending |
     NOT official: var_lnplace and ddqn_g099 are not exported; criteria.csv is made in 12b.
  (i) pqn S 1.2404 / 1.2826 / 1.2706 and pqn_epochs2 S 1.2563 / 1.3147 / 1.3155: equal to the required values.
  (ii) On Abdou's KW61144 λ data (abdou/lambda-sweep, git archive -> job tmp; main's pqn as reference):
       all 15 S values (pqn ×3, λ 0.35/0.5/0.9/1 ×3) equal his lambda_sweep_scores.csv exactly (max |diff| 0).
       Verdicts equal his lambda_sweep_verdicts.csv: 0.35, 0.9 and 1 give "pqn beats candidate" = "0.65 beats
       λ=X"; 0.5 gives "no difference"; λ=0 is pending on both sides. Disagreements: none.
  (iii) Replication (Abdou) vs official S, descriptive only:
     | λ    | seed 0 (A / off / diff)  | seed 1                   | seed 2                   | mean diff |
     | 0.35 | 0.9719 / 0.9090 / +0.0630 | 0.9879 / 0.9241 / +0.0638 | 0.9303 / 0.9402 / -0.0099 | +0.0389 |
     | 0.5  | 1.2010 / 1.0674 / +0.1335 | 1.0935 / 1.1947 / -0.1012 | 1.2435 / 1.2861 / -0.0426 | -0.0034 |
     | 0.9  | 1.0723 / 1.2055 / -0.1332 | 1.1390 / 1.1535 / -0.0144 | 1.0523 / 1.1825 / -0.1302 | -0.0926 |
     | 1    | 0.4649 / 0.3683 / +0.0966 | 0.3110 / 0.6484 / -0.3374 | 0.5395 / 0.5334 / +0.0061 | -0.0782 |

Expected vs. observed (verdicts):
  Expected the script to reproduce step 08a and Abdou exactly: it does (S and verdicts).
  Preview against the §f/§g predictions, NOT official:
    "no λ beats 0.65" holds; "0.65 beats λ=0 and λ=1" holds.
    "E=8 beats E=2" does NOT hold (no difference; E=2's mean is higher, +0.031).
    S̄(E=2) < S̄(E=4) < S̄(E=8) does NOT hold (E=4 is lowest).
  These go into "Claims vs. reality" after 12b.

Surprises / risks:
  - Abdou's "finished push" is not on GitHub. His last commit is ffc526a (10:14 today), the same as in 11f.
  - The handoff's §b description was wrong (see 1). The file was implemented.
  - Two choices are mine, for Abdou's review: the ablation_ln row (pre-registered in the log, f3a7998, not in
    preregistration.md), and the wording of the §c "also reported" verdict.
  - #10 was merged before Abdou reviewed (review requested; merge asked for in this step). Fix forward if he
    comments.
  - Official and replication give the same verdict for all 4 λ values (0.35, 0.9 and 1: "0.65 beats"; 0.5: no
    difference). Single seeds differ by up to 0.34 between the two (λ=1, seed 1).
  - The worktree harness blocks heredocs and compound git commands; the scratch cross-check script lives in
    the job tmp folder (not committed).

Questions for Omar:
  1. Keep the ablation_ln row (08a rule, f3a7998) in criteria.csv? It is pre-registered, but in PROJECT_LOG,
     not in preregistration.md.
  2. Abdou's lambda-sweep branch still has his runs at official paths. Should he move them to
     results/replication/abdou/ in a PR (as Selim did)? Nothing new has been pushed.

Suggested next step: step 12 — export var_lnplace and ddqn_g099 (after ~06:10 Dec 3), then 12b criteria.csv.
Walkthrough:             docs/walkthroughs/step11i.md

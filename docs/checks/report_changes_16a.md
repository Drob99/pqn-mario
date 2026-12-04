# Report changes in step 16a (by section and owner, old -> new)

No number changed (audit: 348 OK, 22 GIVEN, 0 FAIL). No section was restructured.

## Part A (v5, merged in PR #32)

| Section (owner) | Old | New |
|---|---|---|
| Title block (Omar) | \author{… Abdou Ben Romdhane …} | \author{… Abderrahmene Ben Romdhane …} |
| 8 (Omar) | **Abdou Ben Romdhane**: the λ sweep (independent sweep runs, their analysis and verdicts; Sec. 5, 7.1). | **Abderrahmene Ben Romdhane**: the λ sweep (independent sweep runs, analysis and verdicts; Sec. 5, 7.1). ("their" dropped so the longer name stays on one printed line) |

`scripts/check_report_pr.py`: WORD_CAPS 04_results 393 -> 398, 05_ablation 272 -> 276, 07b_lnplacement 348 -> 350
(Omar's explicit OK, option A).

## C1: AI-tell sweep

No hits in the prose, captions or tables. The words checked: notably, crucially, importantly, leverage, robust,
comprehensive, delve, underscore, highlight, pivotal, landscape, showcase, seamless, "it is worth noting",
"in summary", "in conclusion", "not only", moreover, furthermore, additionally. The only em-dash runs are the
`% ----------` rules in `main.tex` comments, which do not print.

## T2: non-standard terms (T1 list protected)

| Section (owner) | Sentence | Old -> new | Why |
|---|---|---|---|
| 4 (Muhammet) | Increasing DDQN's discount lowered its score, … | "its score" -> "its $S$" | "score" meant the metric S, not the game score |
| 4 (Muhammet) | … reported two stages cleared and a score of 40,050. | "a score" -> "a game score" | this is the game's own score (verify.py output) |
| 5 (Abderrahmene) | A had to score higher in all three paired seeds (criterion a). | -> "A's value had to be higher in all three seed pairs (criterion a)." | "score" for the metric; "seed pairs" is the term used everywhere else |
| 3 (Omar) | … because the cut is ours and not the game's. | "the game's" -> "the environment's" | the episode end comes from the environment |

Checked and kept: "decision rule" and "rule" (a statistical decision rule, not a policy), "prediction" (an
experimental prediction), "runs" (training runs, not episodes), "memory" in Sec. 1 (computer memory), "game
score" in Sec. 4.

## C2: one term per concept

| Concept | Fix |
|---|---|
| Double DQN / DDQN | Defined once in the body: Sec. 1 "Double DQN (DDQN)". The abstract, which stands alone, also says "Double DQN (DDQN)" because it uses DDQN. Later "Double DQN" -> "DDQN": Sec. 4 ("the unchanged starter DDQN"), Sec. 6 ("PQN also beat DDQN"), Sec. 9 ("the starter's DDQN"), Table 4 row 2 ("Beats DDQN at equal frames") |
| seed pairs / paired seeds | "seed pairs" everywhere (Sec. 5 fixed, see T2) |

Already consistent (counted over prose, captions and tables): "held-out stage" (4 uses, never "level"),
"LayerNorm" (never "LN" or "layer normalization"), "environment steps" (never "env steps"), "clear share",
"update epochs", "convolution-only".

## C3: rubric check (report only; nothing added)

**Summary and motivation (5%)**
- Problem: Sec. 1, "Combining bootstrapping with function approximation and off-policy data forms the ``deadly
  triad'', under which TD learning can diverge."
- Core idea: Sec. 1, "Gallici et al. (2025) use LayerNorm and parallel sampling to remove the target network and
  replay buffer."
- Key equations: Sec. 1, Eq. 1 (the LayerNorm network) and Theorems 1-2 in words. The λ-return equation (Eq. 2)
  is in Sec. 7.1, and Sec. 1 refers to it.
- Assumptions: Sec. 1, "The theorems also assume decaying step sizes and smooth activations, besides a wide layer
  and $\ell_2$ regularization."
- Which Mario challenge: Sec. 2, "PQN targets two challenges that the course's Mario task makes concrete: the
  risk of unstable TD learning and slow training."

**Implementation and results vs. baseline (10%)**
- Architecture and components: Sec. 3, "The network is the starter's Q-network: three convolutional layers …"
  and the rollout, λ-return, loss and ε sentences.
- Changes for Mario and hyperparameters: Sec. 3 and Table 1, "Most changes follow from running the emulator on
  the CPU, with 16 environments instead of 128."
- Reward shaping: Sec. 3, "The reward is the starter's course reward without extra shaping, scaled by $1/15$ for
  learning."
- Same budget and baseline: Sec. 4, "We trained both methods from scratch … for 5M environment steps per seed,
  counting steps across parallel environments, with 3 seeds each."
- Curves over at least 3 seeds: Fig. 1a, "Lines show the mean over 3 seeds and bands the min--max."
- Held-out metric (max x, completion): Sec. 4 and Table 2, "mean max~$x = 839$ for PQN, $493$ for DDQN …";
  "None of the evaluated checkpoints cleared 2-1."

**Ablation, claims vs. reality, variations (25%)**
- Ablation, the key component removed: Sec. 5, "We removed LayerNorm from PQN and kept the other settings."
  Effect: "The clear share was 0.94 … with LayerNorm, against 0.81 … without it."
- Claims vs. reality, with why they differ: Sec. 6 and Table 4 (5 claims, each with a "Why it differs" cell) and
  the claim box ("Claim." / "Reality.").
- Variations, each with "we changed X because we observed Y":
  - 7.1: "We changed $\lambda$ because we observed that the paper found $\lambda = 0.65$ best in its Atari-10
    experiment …"
  - 7.2: "We changed LayerNorm placement because the ablation in Sec. 5 showed that it improved learning …"
  - 7.3: "We changed the number of update epochs $E$ because we observed, in short pilot runs, that the paper's
    $E = 2$ learned too slowly …"

**Flags (not gaps in content, for the owners to judge):**
- 7.1's "we observed" is an observation about the paper's setting, not about our runs. The other two variations
  observe our own results. The form is met.
- The λ-return equation sits in Sec. 7.1, not in the summary. The summary refers to it, so the key equations are
  covered.

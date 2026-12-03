# Theory compliance (step 13a)

Every theoretical statement in the report: its source, and whether it claims more than the source supports.
Checked on `main` after PRs #24, #21 and #23, plus step 13a's citation changes. Paper locators were checked
against `docs/papers/PQN.pdf`; the Theorem 1–2 wording is in `docs/checks/theorem_wording.md` (step 12d).
Not in the report.

**Rule for this step.** Fix only factual citation errors. Every prose change is listed below for Omar and is
not made here, including in Omar's own sections. One citation change was made: the lecture mapping (item 3 of
the step). No other citation was wrong.

## A. The six statements the step requires

| # | Required statement | Report now | Verdict | Proposed fix (for Omar; not applied) |
|---|---|---|---|---|
| 1 | PQN as run has all three deadly-triad parts: function approximation, bootstrapping, and off-policy data (ε-greedy behavior vs. greedy max target; each rollout reused for 8 epochs × 4 minibatches, so after the first step the data come from an older network) | Sec. 1 defines the triad (S&B Sec. 11.3, Lecture 11), then says of PQN: "Since the data come from the current policy with ε-greedy exploration, they are close to on-policy." It never says that PQN still has all three parts | **FAIL: missing, and "close to on-policy" understates the off-policy part** | Sec. 1 (Omar), replace that sentence: "The data come from the current policy with $\varepsilon$-greedy exploration, but the targets take the greedy max and each rollout is reused for 8 epochs, so the data are still off-policy: PQN as we run it has all three parts of the deadly triad, and the theory relies on LayerNorm, not on on-policy data." |
| 2 | Peng's Q(λ) uses no importance sampling (Kozuno et al., 2021) | Sec. 7a: "PQN computes it backward over each rollout, as in Peng's Q($\lambda$) [Peng and Williams 1996; Kozuno et al. 2021]", with Eq. 2. No sentence on importance sampling | **Not stated** (nothing wrong; the cite is right) | Sec. 7a (Abdou), add after Eq. 2: "Like Peng's Q($\lambda$), it uses no importance-sampling correction, so its target mixes the behavior and greedy policies \parencite{kozuno2021peng}." (~20 words; 07a has 195 of its 207-word cap on main, so a word must go elsewhere) |
| 3 | Theorems 1–2: assumptions not met, so our claims are empirical | Sec. 1: Theorem 1 (negative-definite Jacobian ⇒ TD converges), the off-policy/nonlinear split, Lemma 2, Theorem 2 (ℓ2 on w and M, finite width k′). "The theorems also assume decaying step sizes and smooth activations, besides a wide layer and ℓ2 regularization. Our … network has no ℓ2 term, a constant learning rate and ReLU activations, so our conclusions are empirical rather than guaranteed by the theorems." Sec. 9 repeats "We did not test the ℓ2 term". Table 4 row 5: "Thm. 2 assumes ℓ2 regularization and a wide network; our runs have neither." | **PASS** (wording matches theorem_wording.md). Nit: "narrow" (Sec. 1) and "neither" (Table 4 row 5) say our width is below k′. The paper gives no value for k′, so we cannot know | Optional. Sec. 1: "Our starter network" (drop "narrow"). Table 4 row 5 (Ans): "Thm. 2 assumes ℓ2 regularization and a width above an unspecified k′; we have no ℓ2 term and do not know k′." |
| 4 | Positive reward scaling keeps the greedy policy | Sec. 3: "scaling by a positive constant keeps it and leaves the greedy policy unchanged" | **PASS**. For c > 0, Q^π_{cr} = c·Q^π_r for every π, so argmax_a and the optimal policy are unchanged. Learning dynamics can still change (gradient clipping is not scale-invariant), and the report does not claim otherwise | none |
| 5 | PQN ran 5,000,192 env steps and DDQN 5,000,000 (whole 512-step rollouts), stated once in Sec. 3 | Not stated anywhere. Sec. 4 says "5M environment steps per seed" | **FAIL: missing** | Sec. 3 (Omar), after the rollout sentence: "A PQN run stops after the rollout that reaches 5M, so it ends at 5,000,192 environment steps (9,766 rollouts of 512), against exactly 5,000,000 for DDQN." % src: runs/cand5m_pqn/*/*/summary.json total_env_steps; runs/cand5m_ddqn/*/summary.json total_env_steps. (9,766 × 512 = 5,000,192.) |
| 6 | Held-out protocol: submission fixed by a rule before any 2-1 episode; evaluated once; deterministic | Sec. 4 (Muhammet): "We submitted the final checkpoint of the PQN seed with the highest training S, selected before seeing held-out results." Greedy policy, 10 episodes, fixed no-op delays. Then: "The repeated evaluation matched all 60 shared episodes exactly." | **PARTIAL.** (i) "Selected before seeing held-out results" is true but weaker than the record: the rule (`docs/preregistration.md` §a) was fixed before any 2-1 episode existed, and the submission was fixed at 920b0df before the evaluation. (ii) "The repeated evaluation" is not explained. A reader will think 2-1 was run twice, which contradicts "evaluated once". Fact (step 12a): attempt 1 was aborted for CPU oversubscription and was not read until attempt 2, the official one, was committed. The two agree on all 60 episodes they share. (iii) Determinism: implied by greedy actions plus fixed delays, and shown by that match | Sec. 4 (Muhammet): "We submitted the final checkpoint of the PQN seed with the highest training $S$, a rule fixed before any 2-1 episode was run." And: "The official evaluation ran once; an earlier attempt, stopped for CPU oversubscription and read only afterwards, matched all 60 episodes it shared." (+~12 words; 04_results has 375 of 393 words) |

## B. Every other theoretical statement

| Sec. | Statement (short) | Source | Verdict |
|---|---|---|---|
| 1 | Q-learning target r + γ max_a Q(s′, a) is a bootstrapped estimate | S&B Sec. 6.5; Lecture 10 | OK |
| 1 | Deadly triad: bootstrapping + function approximation + off-policy data ⇒ TD can diverge | S&B Sec. 11.3; Lecture 11 | OK ("can diverge", not "diverges") |
| 1 | DQN: target network + replay buffer | Mnih et al. 2015; Lecture 14 | OK |
| 1 | Double DQN: online net selects, target net evaluates; reduces overestimation | van Hasselt et al. 2016; Lectures 14, 15 | OK |
| 1 | "Both patches cost time and memory, and the target network slows the spread of new information." | The paper's motivation (Gallici et al., Sec. 1, 4.1); not cited on the sentence | OK in substance; no citation on the sentence (optional: add `\parencite[Sec.~1]{gallici2025pqn}`) |
| 1 | Theorem 1, the two-term split, Eq. 1, Lemma 2, Theorem 2; "only the final-layer weights" attributed to the analysis | Gallici et al. Sec. 3.1–3.2, Eq. 5, Lemma 2 (checked in 12d against the PDF) | OK |
| 1 | LayerNorm rescales activations to zero mean, unit variance | Ba et al. 2016 | OK (the learned gain and bias are omitted; harmless) |
| 1 | PQN drops both patches; rollouts, λ-returns, epochs | Gallici et al. Alg. 1 | OK |
| 2 | PQN aims to keep sample efficiency while cutting wall-clock time | Gallici et al. Sec. 1 | OK |
| 3 | LayerNorm after each conv (per pixel over 64 channels) and the dense layer, as in the authors' code | `gallici2025code`; `src/pqn_net.py` | OK |
| 3 | Loss = ½ MSE to G^λ; life loss ends the return; the 2-1 cut-off is bootstrapped because the cut is ours | `src/pqn.py` l.63–80, 119, 143 | OK (truncation vs. termination handled correctly) |
| 3 | Clipping to [−1, 1] "would remove the stage bonus" | Authors' code clips rewards | OK in substance: +500 becomes +1, the same as an ordinary good step ("erase" in Table 1 is the same claim) |
| 4 | The paper credits GPU-vectorized environments for its speed | Gallici et al. Sec. 2.3 (heading "Vectorised environments") | OK |
| 5 | "The theory relies on LayerNorm to replace the target network …, so removing it should slow learning or make the Q-values diverge." | Gallici et al. Sec. 3.2 | **Mild overclaim**: the theory predicts instability, not slower learning. For Omar (Abdou's section): "… so removing it could make the Q-values diverge; we also expected slower learning." |
| 5 | "LayerNorm aids optimization rather than guarding against divergence" | Our data; hedged with "suggests" | OK |
| 6 | Claim box: without LayerNorm, TD without a target network can diverge | Gallici et al. Sec. 3.2; Baird's counterexample Sec. 5.1, Fig. 5a | OK |
| 6 | "… the better learning from LayerNorm mattered more than its stability guarantee" | — | **Nit**: LayerNorm alone has no guarantee; Theorem 2 needs ℓ2 and width k′. For Omar (Ans's section): "… mattered more than its role in the stability analysis." |
| 6, Table 4 | Claims 1–5 and their locators: 50x (abstract), Sec. 2.3, Sec. 5.2 (Atari, vs. DDQN), Sec. 5.5 / Fig. 6c ("λ = 0.65 performs the best by a significant margin"), Sec. 3.2 | PQN.pdf | OK (all locators found in the PDF) |
| 6 | "Since no arm diverged, this result is about performance, so it neither confirms nor refutes the theory." | — | OK; scoped correctly |
| 7a | Eq. 2 (Peng-style backward recursion); λ = 0 gives the one-step Q-learning target | Peng and Williams 1996; Kozuno et al. 2021; `src/pqn.py` `lambda_returns` | OK |
| 7a | "with λ = 1 it is the return truncated at the end of the 32-step rollout" | `src/pqn.py` l.68: R_{T−1} = r + γ max_a Q(s_T, a) | **Nit**: it is truncated *and bootstrapped* with max_a Q at the rollout's end; "truncated" alone suggests no bootstrap. For Omar (Abdou): "… the multi-step return to the end of the 32-step rollout, bootstrapped there." |
| 7a | λ-return mixes one-step and multi-step targets | S&B Ch. 12 (not in the lectures) | OK |
| 7b | The wide-network analysis points to the layer before the output; stability analysis used as a performance hypothesis | Gallici et al. Sec. 3.2 | OK; stated as our hypothesis |
| 7b | Activation-norm result "cannot establish causation, but it is consistent with …" | Our diagnostic | OK |
| 7c | Like PPO, PQN trains on each rollout E times | Schulman et al. 2017; Lecture 19 | OK |
| 9 | ℓ2 term not tested; limits of 3 seeds, 5M steps, one held-out stage | — | OK |
| Abstract | "PQN, which replaces both with LayerNorm and parallel environments"; "Removing LayerNorm lowered learning but caused no divergence" | Sec. 1, Sec. 5 | OK |

## Summary for Omar

- FAIL, to add: item 1 (deadly triad, Sec. 1, Omar) and item 5 (5,000,192 vs. 5,000,000, Sec. 3, Omar).
- Partial, to reword: item 6 (held-out protocol, Sec. 4, Muhammet).
- Not stated: item 2 (no importance sampling, Sec. 7a, Abdou).
- Nits: "narrow" / "neither" (Sec. 1, Table 4); "slow learning" (Sec. 5); "stability guarantee" (Sec. 6); "truncated"
  (Sec. 7a).
- All five need prose changes in sections that belong to Omar or to members, so none is applied in step 13a.

## Step 13b: resolution

Omar approved every fix, including in members' sections, so each was applied, with the wording adjusted as Omar
asked. The old -> new list, by section and owner, is in `docs/checks/report_changes_13b.md`.

| # | Resolution |
|---|---|
| 1 Deadly triad | Sec. 1: three sentences replace "close to on-policy" (function approximation, bootstrapping, off-policy data from greedy targets vs. ε-greedy actions and epoch reuse; parallel environments make the data fresh, not on-policy; LayerNorm gives stability) |
| 2 Peng / Kozuno | Sec. 1, after the λ-return sentence. Checked against Kozuno et al.'s arXiv abstract (2103.00107): the convergence condition is quoted from it ("provided that the behavior policy slowly tracks a greedy policy"). The abstract does not mention importance sampling. It calls Peng's Q(λ) "non-conservative": unlike conservative methods, it does not cut traces. "No importance-sampling correction" is read off Eq. 2 and Peng and Williams' algorithm, not off the abstract. The paper body was not read |
| 3 Theorems | unchanged; "narrow" removed (Sec. 1); Table 4 row 5 now says the width threshold k′ is unspecified |
| 4 Reward scaling | unchanged (correct) |
| 5 Step counts | Sec. 3: "Since PQN collects 512 steps per rollout, its runs end at 5,000,192 environment steps, 192 more than DDQN's 5,000,000 (0.004%)." Audited against all 33 PQN and 6 DDQN summaries |
| 6 Held-out | Sec. 4: "ran once to completion"; the aborted run is explained; deterministic; the submission was "chosen by a rule fixed before any 2-1 episode" |
| Nits | "stability guarantee" -> "role in the stability analysis" (Sec. 6); λ = 1 "bootstrapped there with max_a Q" (7a). Sec. 5's "slow learning" was already resolved by Abdou's revision ("We expected slower learning or divergent Q-values", our expectation, not the theory's): no change |

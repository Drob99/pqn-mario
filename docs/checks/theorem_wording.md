# Theorem wording check (step 12d)

Source: Gallici et al., "Simplifying Deep Temporal Difference Learning", ICLR 2025, arXiv:2407.04811 —
`docs/papers/PQN.pdf` (on Ibex; git-ignored by `.gitignore` l.29 `docs/papers/*.pdf`, so not in the repo).
Page numbers are the paper's printed page numbers. Math is transcribed from the PDF.

Not in the report PDF. Purpose: every sentence of Sec. 1 about Theorems 1 and 2 must claim no more than the paper.

## Theorem 1 (p. 5)

**Paper, exact:**
> **Theorem 1** (TD Stability). *Let Assumptions 1 and 2 hold. If the TD criterion holds then the TD updates in
> Eq. (1) converge with: lim_{i→∞} E[‖φ_i − φ*‖²] = 0.*

where (p. 5) the **TD Stability Criterion** is: "Define the TD Jacobian as J(φ) := ∇_φ δ(φ). The TD stability
criterion holds if the Jacobian is negative definite, that is: vᵀJ(φ)v < 0 for any test vector v ≠ 0 and φ ∈ Φ,
except possibly on a set of measure 0."

After the theorem (p. 5), not part of it: "We can split the TD Jacobian condition into two separate off-policy and
nonlinear components: vᵀJ(φ)v = C_OffPolicy(Q_φ, d^μ) + C_Nonlinear(Q_φ), whose negativity ensure the overall TD
stability criterion is satisfied" (Eqs. 3–4).

**Our Sec. 1, step 12c (v1):** "Their Theorem 1 states, in words, that TD is stable when two terms of its update are
bounded: an off-policy term and a term from the network's nonlinearity."
**Verdict: claims more / different.** Theorem 1 is a convergence result conditional on the Jacobian criterion; the
two-term split comes after it, and the terms must be *negative*, not merely bounded. **Changed.**

**Our Sec. 1, step 12d (v2):** Theorem 1 = TD converges if the expected TD update has a negative-definite Jacobian;
the paper then splits this condition into an off-policy and a nonlinear term, and either can break it.

## Lemma 2 and Theorem 2 (p. 6)

**Paper, the network (Eq. 5):** Q^k_φ(x) = wᵀ σ_Post ∘ LayerNorm^k[σ_Pre ∘ Mx], with φ = [wᵀ, Vec(M)ᵀ],
M ∈ ℝ^{k×d}, every row ‖m_i‖ bounded, ‖w‖ bounded.

**Paper, exact:**
> **Theorem 2.** *Let Assumption 2 apply. Using the LayerNorm regularised TD update δ^k_reg(φ, ς) in Eq. (9), there
> exists some finite k′ such that the TD stability criterion holds for all k > k′.*

Eq. (9): δ^k_reg(φ,ς) := δ^k(φ,ς) − (η(γL_Post/2)² [w; 0] + (η − 1)[0; Vec(M)]), for any η > 1 — an ℓ2 term on the
final-layer weights w **and** on the matrix M.

Context sentences (p. 6): "Deeper networks with more LayerNorm layers may be used in practice, however our analysis
reveals that only the final layer weights affect the stability of TD with wide LayerNorm neural networks." Lemma 2:
C_Nonlinear = O(‖v‖²/√k) → 0 as k → ∞; C_OffPolicy ≤ ‖v_w · γL_Post/2‖² + O(‖v_M‖²/k), a residual that the ℓ2 term
of Eq. (9) removes.

p. 7: "Aside from Baird's counterexample, we find LayerNorm without ℓ2 regularisation can stabilise all environments
in our extensive empirical evaluation in Section 5."

**Our Sec. 1, v1:** "Theorem 2 studies the network Q(x) = wᵀσ(LayerNorm(Mx)) … It shows that, as the layer grows
wide and with ℓ2 regularization on w, the nonlinear term vanishes and the off-policy term is controlled. Only the
final-layer weights then affect stability (Sec. 3.2)."
**Verdict: claims more in two places.** (1) ℓ2 is on w and M, not only w. (2) The theorem gives a finite width k′,
not a limit statement; the vanishing nonlinear term is Lemma 2. Also, v1's Eq. dropped σ_Pre. "Only the final-layer
weights" is the paper's own sentence (Sec. 3.2), not the theorem: kept, attributed to the analysis. **Changed.**

**Our Sec. 1, v2:** the network with σ_Pre and σ_Post; Lemma 2 bounds both terms; Theorem 2 adds ℓ2 regularization
of the weights (w and M) and shows that above some finite width the criterion holds; the "only the final-layer
weights" sentence attributed to the paper's analysis.

## Every assumption the paper states (Theorems 1–2)

| Assumption | Paper | Ours |
|---|---|---|
| Assumption 1 (p. 3): Robbins–Monro step sizes, Σα_i = ∞, Σα_i² < ∞ | Theorem 1 | **No**: constant learning rate (Adam, lr 2.5e-4) |
| Assumption 2 (p. 4): parameter set Φ compact and convex; δ(φ, ς) Lipschitz in φ, ς | Theorems 1, 2 | Not enforced (no projection; the paper says projection "should not be required in practice") |
| Assumption 2: samples i.i.d. from d^μ or from a geometrically ergodic Markov chain | Theorems 1, 2 | Not checked (parallel rollouts, episodic resets) |
| MDP (p. 3): bounded rewards in [−r_max, r_max], γ ∈ [0, 1) | throughout | Yes: course reward, γ 0.99 (stage bonus +500 is large but bounded) |
| Eq. 5 (p. 6): rows of M and w bounded | Theorem 2 | Not enforced |
| σ_Pre, σ_Post C² with bounded 2nd derivatives; σ_Post L_Post-Lipschitz, σ_Post(0) = 0 | Theorem 2 | **No**: ReLU is not C² |
| ℓ2 regularization of w and M, η > 1 (Eq. 9) | Theorem 2 | **No**: l2_final = 0 |
| Width k > k′ (finite but unspecified) | Theorem 2 | Unknown: dense layer 512, convolutional layers 64 channels |
| LayerNorm placement: one LayerNorm before the final linear layer (Eq. 5) | Theorem 2 | Yes, plus LayerNorm after each convolutional layer |

Sec. 1 (v2) names the three assumptions we clearly break and that matter most: no ℓ2, a constant step size, and a
narrow network (plus non-smooth ReLU). It keeps "our claims are empirical".

## Note outside Sec. 1 (not changed in 12d; for Ans)

Table 3 row 5 and Sec. 6 cite "(Sec. 3.2, Thm. 2)" for "only the final-layer weights affect TD stability in wide
LayerNorm networks". That sentence is in Sec. 3.2's text (p. 6), before Lemma 2, not in Theorem 2 itself; citing
"Sec. 3.2" alone would be exact.

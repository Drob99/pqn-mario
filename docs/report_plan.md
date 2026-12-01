# Report plan (≤ 8 pages), PQN on Super Mario Bros

The handout §4 fixes the 9 sections and the 8-page maximum. Source of truth for the content: the handout,
`docs/preregistration.md`, `docs/conditions.md`, and the CSVs in `results/`.

## Rules for every writer

1. **Every claim points to something checkable**: a figure, a table, an equation, a paper section, or a CSV
   number. If you can't point to one, cut the claim.
2. **Numbers only from the CSVs**: `results/analysis/*.csv`, `results/heldout/*.csv` and the exports. Never
   type a number from memory or from a chat. Omar's step 13 audits every number.
3. **Mean ± spread over 3 seeds**, never the best seed. The only exception is the submitted checkpoint, which
   is named as such.
4. Variations use the handout's form: **"we changed X because we observed Y"**.
5. Negative and surprising results are stated plainly. They are worth marks in §6.
6. **Over your budget? Cut words.** Never shrink the font, margins or spacing.
7. Edit only your own `.tex` file. Ask Omar for anything outside it.
8. Clear, simple English. Define each symbol the first time it appears. Introduce one idea at a time.
9. Follow `docs/writing_style.md` (paragraph pattern: claim → why → evidence with source → "This shows that …")
   and use American spelling, so the report reads in one voice.

Table names: sections refer to tables by label with \cref, never by number. LaTeX numbers them 1–4:
hyperparameters (plan's Table 0), held-out results, criteria, claims.

## Page budget and owners

References do not count toward the 8 pages (TA, 1 Dec).

| § | Title | Owner | Pages | Figures / tables | File |
|---|---|---|---|---|---|
| | Title + abstract (≤ 120 words) | Omar | 0.3 | | `main.tex` |
| 1 | Paper summary | Omar | 0.9 | Eqs.: TD stability condition (Thm 1, in words + one line), Q(x)=wᵀσ(LN(Mx)) (Eq. 5), the λ-return | `01_summary.tex` |
| 2 | Why this paper for Mario | Selim | 0.4 | | `02_why_mario.tex` |
| 3 | Implementation | Omar | 1.0 | **Table 0**: hyperparameters, ours vs. PQN Table 5, with the reason for each change | `03_implementation.tex` |
| 4 | Results vs. baseline | Muhammet | 1.2 | **Fig. 1** (a: training S, b: held-out 2-1 max_x); **Table 1** (held-out results) | `04_results.tex` |
| 5 | Ablation | Abdou | 0.9 | **Fig. 2** (a: S on/off, b: gradient norm); **Table 2** (criteria, shared with §7) | `05_ablation.tex` |
| 6 | Claims vs. reality | Ans | 1.0 | **Table 3** (claims), 1 claimbox | `06_claims.tex` |
| 7 | Design variations (Selim's Experiments A–C) | 7 intro: Selim; 7.1 Abdou; 7.2 Selim; 7.3 Ans | 1.5 (0.05 + 0.5 + 0.55 + 0.4) | **Fig. 3** (a: λ sweep, b: LN placement, c: epochs vs wall-clock); Table 2 rows | `07_variations.tex`, `07a_lambda.tex`, `07b_lnplacement.tex`, `07c_epochs.tex` |
| 8 | Contribution statement | Omar (each member sends their own 2 lines) | 0.3 | | `08_contributions.tex` |
| 9 | Limitations and conclusions | Selim (everyone sends 1–2 bullets by Thu 21:00) | 0.4 | | `09_limitations.tex` |
| | **Total** | | **7.9** | 3 figures, 4 tables | |

Rubric weights for orientation: §5–§7 carry 25% and get 3.4 pages. §3–§4 carry 10% and get 2.2 pages, mostly
figures and tables. §1–§2 carry 5% and get 1.3 pages.

## Section contents (the placeholder bullets in each `.tex` file)

**§1 Paper summary (Omar).**
- The problem: off-policy TD with function approximation can diverge (the deadly triad, Lecture 11). DQN
  patches this with a target network and replay buffer, which cost memory and wall-clock time.
- The core idea: LayerNorm (+ ℓ2) makes TD provably stable, so both can be removed (PQN §3; Thm 1, Thm 2;
  Eq. 5).
- The algorithm: online Q(λ) with many parallel envs (Algorithm 1, λ-return).
- Assumptions: wide final layer, LN placement, on-policy-ish data from parallel envs. State them, because §7.2
  tests one of them.

**§2 Why this paper for Mario (Selim).**
- The challenges it targets: sample efficiency / wall-clock, and stable TD.
- What it does not target: exploration. Mario's reward is dense.
- One sentence on why PQN beat DRND and Explore-Go in our smoke tests (`docs/group/paper_choice_memo.pdf`),
  without presenting them (handout: "abandoned papers are not presented").

**§3 Implementation (Omar).**
- Architecture (starter CNN + previous-action branch, LN per pixel over channels after each conv and after the
  512 layer), rollout (16 envs), λ-returns, loss, ε schedule.
- Changes for Mario, each with its reason: reward scale 1/15, 8 epochs, ε over 300k steps, life-loss as
  terminal, truncation bootstrapped, PyTorch default init.
- Table 0.
- Reward: the starter course reward (stage bonus 500). No extra shaping.

**§4 Results vs. baseline (Muhammet).**
- Same 5M env-step budget, 3 seeds, DDQN from scratch (starter config, γ = 0.9).
- Fig. 1, Table 1, wall-clock, the submitted checkpoint + its verify.py line.

**§5 Ablation (Abdou).**
- Remove all LN, nothing else. The prediction, the pre-registered criterion, the verdict (Table 2), Fig. 2.
- Diagnostics: LN helps learning; no divergence without it. Point to §6.

**§6 Claims vs. reality (Ans).**
- Table 3, with 6–8 rows: speed, sample efficiency vs. DDQN, divergence without LN, gradient clipping, reward
  clipping vs. scaling, λ, final-layer LN, our cost model. Then one or two sentences per row on why. One
  claimbox.

**§7 Design variations (Abdou 7.1, Selim 7.2, Ans 7.3; Selim's Experiments A–C).**
- 7.1, "we swept λ over {0, 0.35, 0.5, 0.65, 0.9, 1} because ...": prediction, criterion, verdicts, Fig. 3a.
- 7.2, "we changed where LN sits because ...": the 2×2 design, the gap fraction f, activation norms, the
  verdict, Fig. 3b.
- 7.3, "we changed the number of update epochs because ...": per-env-step verdicts, the wall-clock cost,
  Fig. 3c.

**§8 Contribution statement (Omar).**
- One line per member: the code files they developed and the sections they wrote. It must match
  `docs/tasks/*.md` and the git authorship.
- One sentence on tools, if the course policy requires it (e.g. "Code was developed with the help of an AI
  coding assistant; every member reviewed and can explain the code they own").

**§9 Limitations and conclusions (Selim).**
- Limitations: 5M steps and 3 seeds; one held-out level; training-level S for the verdicts; the DDQN baseline
  keeps the starter γ; no ℓ2 tested.
- Future work: Ans's world-model idea; more levels.
- Three conclusions, each pointing back to its section.

## Figures and tables: who produces each, from what

| Item | Produced by | Script | Data |
|---|---|---|---|
| Table 0 | Omar (handwritten) | | configs |
| Fig. 1 | Ans | `scripts/make_figures.py` | exports + `results/heldout/summary.csv` |
| Table 1 | Muhammet | `scripts/eval_heldout.py` (summary step) | `results/heldout/` |
| Fig. 2 | Ans | `scripts/make_figures.py` | exports |
| Table 2 | Abdou | `scripts/analyze_conditions.py` | exports + held-out summary |
| Table 3 | Ans (handwritten) | | repo evidence, cited in comments |
| Fig. 3 | Ans | `scripts/make_figures.py` | exports + `criteria.csv` |

## Palette (from PLAN.md, extended for the variations)

Ink #2E3440 text · Slate #4C6A92 headings/links · Sage #7FA38A method · Dusty Rose #C48B8B ablation ·
Warm Grey #8C8C8C baseline · Ochre #C9A66B variation 1 · Plum #8E7BA6 variation 2 · Teal #6A9FA0 variation 3 · Sand #F5F1E8 boxes.

Line styles carry the condition as well as colour: method solid, ablation dashed, baseline dotted, variations
dash-dot.

## Writing timeline

| When | What |
|---|---|
| Tue 1 Dec, evening | Skeleton compiled (Omar, step 10) |
| Wed 2 Dec, 22:00 | Drafts of everything that doesn't depend on final numbers: §1, §2, §3, the setup parts of §4–§7 |
| Thu 3 Dec, 17:30 | Final figures (Ans) |
| Thu 3 Dec, 21:00 | All sections drafted with final numbers; §8 lines and §9 bullets sent |
| Fri 4 Dec, 08:00–13:00 | Integrated PDF, number audit, page count (Omar, step 13) |
| Fri 4 Dec, 13:00–16:00 | Fresh-clone reproducibility check (Omar, step 14) |
| Fri 4 Dec, 15:00–17:30 | Everyone reads the PDF; typos to Omar |
| Fri 4 Dec, 21:00 | Freeze |
| Fri 4 Dec, 22:00 | Submit (deadline 23:59) |

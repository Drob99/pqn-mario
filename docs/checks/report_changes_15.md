# Report changes in step 15 (by section and owner, old -> new)

Base: main at d42bd00 (Ans's PR #31 merged first). Omar's edits are applied on top. Where an edit targets a sentence
Ans changed in #31, Omar's version is used and the row says so. No number changed (audit: 348 OK, 22 GIVEN, 0 FAIL).

**Status: not merged.** The body is 8.04 pages before the references. Item 9's procedure ran to its end: cuts A1-A3
were applied, then Fig. 3 was reduced 10%, which saved nothing and was reverted. Item 9 says to stop there.

## Title block and abstract (Omar)

| Where | Old | New |
|---|---|---|
| Subtitle | CS224 Introduction to Reinforcement Learning, KAUST, Fall 2026 | CS224 Reinforcement Learning, KAUST, Fall 2026 |
| Abstract, first sentence (item 2: no opening question) | Can deep Q-learning on Super Mario Bros.\ drop the target network and replay buffer? | We test whether deep Q-learning on Super Mario Bros.\ can drop the target network and replay buffer. |
| Abstract | PQN, which replaces both with LayerNorm and parallel environments | PQN, which removes both and uses LayerNorm with parallel environments |

## Sec. 1 (Omar)

| Old | New |
|---|---|
| Gallici et al. (2025) argue that normalization can replace both patches. | Gallici et al. (2025) use LayerNorm and parallel sampling to remove the target network and replay buffer. |
| LayerNorm rescales each layer's activations to zero mean and unit variance. | LayerNorm normalizes a layer's activations using their mean and variance. |
| … PQN relies on LayerNorm for stability. | … PQN uses LayerNorm for stability, while the theoretical guarantee also requires $\ell_2$ regularization. |

## Sec. 3 / Table 1, hyperparameters (Omar)

| Old | New |
|---|---|
| LayerNorm: every layer (both columns) | LayerNorm: every hidden layer |

## Sec. 4 (Muhammet)

| Old | New |
|---|---|
| The paper credits GPU-vectorized environments for its speed (Sec. 2.3); Mario's emulator cannot use them. | The paper credits vectorized environments and fewer gradient updates for its speed (Sec. 2.3 and 5.2); Mario's emulator runs on the CPU. |
| Fig. 1 caption: "… Lines show the mean over 3 seeds and bands the min--max." | "… and bands the min--max. PQN is solid with circles, DDQN dotted with triangles, DDQN with $\gamma = 0.99$ dashed with crosses, and the random policy thin dash-dot." |

## Sec. 5 (Abdou)

| Old | New |
|---|---|
| LayerNorm helps the paper justify dropping the target network (Sec. 3.2). | LayerNorm is part of the paper's reason for removing the target network (Sec. 3.2); the theorem also requires $\ell_2$ regularization. |
| Fig. 2 caption: "… bands the min--max." | "… bands the min--max: PQN solid with circles, PQN without LayerNorm dashed with squares." |

## Sec. 6 and Table 4 (Ans; Omar's version over #31 where both touched a sentence)

| Where | Old (after #31) | New |
|---|---|---|
| Opening (over #31) | Three held in direction, one held in part, and one could not be tested. | Three empirical findings held in direction. Our experiments did not directly test the two theoretical claims. |
| Speed (Omar's speed edit, applied here too for consistency) | The paper credits its speed to environments that run on the GPU (Sec. 2.3), but … | The paper credits vectorized environments and fewer gradient updates for its speed (Sec. 2.3 and 5.2), but … |
| Box, claim | Without LayerNorm, TD learning without a target network can diverge (Sec. 3.2). | The paper shows that LayerNorm improves performance and can help stabilize TD learning (Sec. 3.2, 5.1 and 5.5). |
| Box, last line | In Mario, LayerNorm helped learning, and we saw no divergence for it to prevent. | In Mario, LayerNorm improved learning, but neither condition diverged. |
| After the box (over #31) | Our runs do not contradict this claim, which says only that TD can diverge. | This does not contradict the paper, because its divergence test used Baird's deliberately unstable example. |
| Final-layer paragraph (over #31, whole paragraph) | The final-layer claim held only in part. The paper's analysis says … No arm diverged, so this result is about performance and does not test the theory. | The paper's final-layer analysis motivated our placement experiment, but the two are not the same test. The paper studies the output weights and TD stability (Sec. 3.2). We studied where to place LayerNorm and measured performance (Sec. 7.2). Our result therefore neither confirms nor rejects the theory. |
| Table 4, row 1, why | The paper credits its speed to environments vectorized on the GPU (Sec. 2.3). | The paper credits vectorized environments and fewer gradient updates (Sec. 2.3; Sec. 5.2). |
| Table 4, row 3, paper | Without LayerNorm, TD can diverge (Sec. 3.2; Sec. 5.1, Fig. 5a) | LayerNorm improves Atari performance and, with $\ell_2$ regularization, stabilizes Baird's counterexample (Sec. 5.1; Sec. 5.5; Fig. 5a) |
| Table 4, row 3, why | Fig. 5a is Baird's counterexample, built to diverge. Mario with Adam, scaled rewards and a 5M budget likely stays in a stable regime. | Our Mario runs did not diverge, but the paper does not claim that every task without LayerNorm must diverge. |
| Table 4, row 5, paper (over #31) | In a wide enough LayerNorm network, only the final output weights affect the remaining TD instability, which $\ell_2$ regularization controls (Sec. 3.2). The paper reports no ablation with LayerNorm on the last hidden layer alone | In a wide LayerNorm network, the paper's remaining stability term comes from the final output weights (Sec. 3.2) |
| Table 4, row 5, why (over #31) | A placement and performance result, not a direct test of Thm. 2: we used no $\ell_2$ term, cannot check the required width $k'$, and saw no divergence. | Our test changed LayerNorm placement and measured performance, so it did not directly test this claim. |
| Table 4 row lines | `\hline` between every row | unchanged (#31 already added them; item 5 satisfied) |

The "ours" cells keep their numbers (row 3: S 1.26 vs. 0.86, largest $|Q|$ 1,361-1,465; row 5: 65% and 1%).

## Sec. 7 (Selim, intro) / 7.1 (Abdou) / 7.2 (Selim) / 7.3 (Ans)

| Where | Old | New |
|---|---|---|
| Fig. 3 caption | (a) Final $S$ against $\lambda$; dots are seeds, and the circled point is … (b) … bars are means … (c) … for $E = 2$, 4 and 8 update epochs … | (a) … the dash-dot line with diamonds is the mean, dots are seeds, and the open circle is … (b) … bars (each with its own hatch) are means … (c) … for $E = 2$ (dash-dot, triangles), 4 (dashed, diamonds) and 8 (PQN, solid, circles) update epochs … |
| 7.1 first sentence | … because we observed that PQN's 0.65 was tuned only on Atari (Sec. 5.5), … | … because we observed that the paper found $\lambda = 0.65$ best in its Atari-10 experiment (Sec. 5.5), … (handout form kept) |
| 7.2 first sentence | … while the paper's wide-network analysis points to the layer immediately before the output (Sec. 3.2). | … while the paper studies a model with LayerNorm immediately before the output (Sec. 3.2). It does not prove that this is the best placement in a deep CNN. |
| 7.2 | We treated the stability analysis as a performance hypothesis, … | We used the analysis to motivate a performance hypothesis, … |
| 7.2, cut A2 (approved) | The activation diagnostic may explain the partial dense-only gain. | (deleted) |
| 7.3, cut A1 (approved) | \Cref{fig:variations}c shows the three settings against wall-clock time. | (deleted) |

## Sec. 8 (Omar; team decision, Omar's update to item 4)

Old:
> **Omar Bahaeldin Abdalla** implemented PQN (network, rollouts, λ-returns, training loop), and ran the training
> and held-out evaluations on the cluster. Omar also wrote the analysis and decision-rule scripts, prepared the
> submission, and wrote the first full draft of the report.
> **Muhammet Annayev** wrote the held-out evaluation harness and its tests, and the job scripts for the λ sweep, and
> is responsible for Section 4.
> **Abdou Ben Romdhane** reran the λ sweep independently on a separate machine and analyzed it, and is responsible
> for Sections 5 and 7.1.
> **Salim Ksous** implemented the LayerNorm placement switch and the activation-norm diagnostic, and reran the
> placement experiment independently, and is responsible for Sections 2, 7.2 and 9.
> **Ans Rehman** built the figure pipeline, the color palette, an update-count test and the claims table, and is
> responsible for Sections 6 and 7.3.
> Code and text were developed with the help of an AI assistant; every member reviewed and can explain the parts
> they own.

New:
> All five members contributed equally, discussed every design decision together, and each reviewed and can explain
> the full code and all experiments.
> **Abdou Ben Romdhane** was responsible for the λ sweep (λ-return tests, sweep runs and analysis; Sections 5 and 7.1).
> **Ans Rehman** was responsible for the figures and the claims-vs.-reality analysis (figure pipeline; Sections 6 and 7.3).
> **Muhammet Annayev** was responsible for the held-out evaluation and baseline comparison (evaluation harness; Section 4).
> **Omar Bahaeldin Abdalla** was responsible for the core PQN implementation and training runs (Sections 1 and 3).
> **Salim Ksous** was responsible for the LayerNorm-placement variation (placement switch, activation diagnostics; Sections 2, 7.2 and 9).
> Code and text were developed with the help of an AI assistant; every member reviewed and can explain the parts
> they own.

Members are in alphabetical order by first name, as in Omar's list. The member lines form one paragraph, one line
break each: separate paragraphs cost 0.16 pages (8.25 -> 8.09).

## Sec. 9 (Selim)

| Old | New |
|---|---|
| Future work could test more held-out stages, pre-register a final-layer $\ell_2$ arm, and run the emulator in larger batches. (cut A3, approved) | (deleted) |

## Design (main.tex, Omar; item 6)

- Text, section and subsection titles, title, subtitle and captions: black (was Slate/Ink).
- The rule under section titles: black (was Slate at 40%), same 0.4 pt.
- Links: `hyperref` with `hidelinks` (they still work, with no color or box).
- Claim box: white background, thin black frame, square corners (was a Sand fill and a Slate frame).
- No change to the document class, font, font size, margins or spacing.

## Figures (Ans's pipeline; item 7)

- Every condition has its own color, line style and marker (report/palette.md table). New dark, distinct colors:
  method Green, ablation Red, baseline DarkGrey, γ = 0.99 LightGrey, λ Gold, placement Purple, E = 2 Orange,
  E = 4 Blue. Figure text is black.
- Legends use full names ("DDQN (baseline)", "PQN (method), E = 8 epochs", "PQN, λ sweep (mean of 3 seeds)", …).
  Fig. 3a adds a legend entry for the λ = 0.65 circle.
- Fig. 3b: each bar has its own hatch. Ticks: none / conv. only / dense only / all (PQN).
- Fig. 3c: the epoch arms differ in line style (solid / dash-dot / dashed) and marker (o / v / D). The markers are
  staggered so the overlapping curves do not hide each other's markers.
- Axis labels carry units: environment steps (millions), wall-clock time (hours), max x-position on 2-1 (pixels),
  S (stages per episode).
- Fig. 1's legend now shows the γ = 0.99 dashed line from panel (a), not the error bar from panel (b).
- The figure heights are unchanged (Fig. 3 at 4.5 cm saved nothing and was reverted). All text is 8 pt at printed
  size (the figures are drawn 16.6 cm wide = `\textwidth`).

## References (item 3 and item 8)

- The course note in all five lecture entries is now "CS224 Reinforcement Learning, KAUST, Fall 2026".
- Metadata added after verification: Mnih et al. doi 10.1038/nature14236; van Hasselt et al. volume 30, number 1,
  doi 10.1609/aaai.v30i1.10295; Peng and Williams doi 10.1007/BF00114731; Kozuno et al. PMLR volume 139,
  pages 5794-5804.

## Step 15b: Omar's answers (applied after the stop at 8.04 pages)

| Section (owner) | Old (step 15) | New |
|---|---|---|
| 6 (Ans), opening | Three empirical findings held in direction. | Four empirical findings held in direction. |
| 6 (Ans), speed paragraph | PQN was also faster in our setting, but by much less. | PQN was faster in our setting, but by much less. ("also" counted speed a second time) |
| 8 (Omar), opening | … can explain the full code and all experiments. | … can explain the full code and all experiments. Each member was responsible for one area: (O1) |
| 8, Abdou | **Abdou Ben Romdhane** was responsible for the λ sweep (λ-return tests, sweep runs and analysis; Sections 5 and 7.1). | **Abdou Ben Romdhane**: the λ sweep (independent sweep runs, their analysis and verdicts; Sec. 5, 7.1). |
| 8, Ans | **Ans Rehman** was responsible for the figures … (figure pipeline; Sections 6 and 7.3). | **Ans Rehman**: the figures … (figure pipeline; Sec. 6, 7.3). |
| 8, Muhammet | **Muhammet Annayev** was responsible for the held-out … (evaluation harness; Section 4). | **Muhammet Annayev**: the held-out … (evaluation harness; Sec. 4). |
| 8, Omar | **Omar Bahaeldin Abdalla** was responsible for the core PQN implementation and training runs (Sections 1 and 3). | **Omar Bahaeldin Abdalla**: the core PQN implementation and training runs (PQN learner; Sec. 1, 3). |
| 8, Salim | **Salim Ksous** was responsible for the LayerNorm-placement variation (…; Sections 2, 7.2 and 9). | **Salim Ksous**: the LayerNorm-placement variation (…; Sec. 2, 7.2, 9). |
| 8, AI sentence | … with the help of an AI assistant; every member reviewed and can explain the parts they own. | … with the help of an AI assistant, and every member reviewed and can explain all of it. |

All five member lines take one printed line each, and each has one area, a parenthesis of one or two items, and
section numbers. "PQN learner" was added to Omar's line so that every line names a code item. The section numbers
are written "Sec. 5, 7.1" (plain `\ref`), the same for all five lines, so that every line fits on one line.

Body: 7.93 pages before the references (was 8.04).

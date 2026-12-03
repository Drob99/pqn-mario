# Candidate cuts (step 14) — NOT applied; for owners to agree

The report body is 7.99 pages before the references (`scripts/lint_report.py`). These are ready-made cuts in case
a Friday edit pushes it past 8. Each one:
- removes one whole sentence;
- contains no number (nothing the audit checks is lost);
- removes no claim that is not made elsewhere.

**Measured, not estimated.** Each cut was applied alone in a scratch worktree of `omar/step14`, the report was built,
and `lint_report.py` gave the page count ("body"). Then the cuts were applied cumulatively. Words are counted with
LaTeX commands as one word.

**What the measurement shows.** Page 8 is pure text: the end of 7.2, then 7.3, 8 and 9. All floats (figures, tables)
sit on earlier pages.
- A cut **on page 8** (group A) moves the end of the body up by one line: −0.02 pages each, and they add up.
- A cut **before page 8** (group B) shortens its section, but the space goes into the float pages; page 8 still
  starts with the same sentence and the body stays at 7.99. Even all five group-B cuts together, plus three more
  from Sec. 1, 3 and 9, saved 0.00 pages.
- Group B is still useful: it lets an owner **add** a sentence to their own section on Friday without moving the
  floats, so the page count holds.

## Group A — on page 8: each saves one line (−0.02 pages)

| # | Section (owner) | Exact sentence to delete | Words | Body alone | Why it is safe |
|---|---|---|---|---|---|
| A1 | 7.3 Update epochs (Ans) | `\Cref{fig:variations}c shows the three settings against wall-clock time.` | 9 | 7.97 | Sec. 7's opening sentence already points to Fig. 3, and the caption describes panel (c). The wall-clock numbers (1.29 h vs. 1.45 h) stay in the text above it |
| A2 | 7.2 Where LayerNorm goes (Selim) | `The activation diagnostic may explain the partial dense-only gain.` | 9 | 7.97 | A topic sentence. The next sentences describe the diagnostic, its numbers and its hedged reading ("This cannot establish causation, but it is consistent with …"). No claim is lost |
| A3 | 9 Limitations and conclusions (Selim) | `Future work could test more held-out stages, pre-register a final-layer $\ell_2$ arm, and run the emulator in larger batches.` | 20 | 7.97 | Future work is not one of the handout's required items for Sec. 9. Each limitation it answers is still stated: 3 seeds and 5M steps, only stage 2-1, the untested ℓ2 term. Loses the outlook, not a result |

Cumulative, in the order A1, (two short Sec. 9 sentences, see below), A2, A3: 7.97 → 7.97 → 7.95 → **7.93 pages**.

The two short Sec. 9 sentences were also measured and save no line, alone or combined:
- "Our evidence has clear limits." (5 words);
- "We draw three conclusions." (4 words).

## Group B — before page 8: shorten a section (saves 0 pages now; offsets a same-section addition)

| # | Section (owner) | Exact sentence to delete | Words | Section length change | Why it is safe |
|---|---|---|---|---|---|
| B1 | 4 Results vs. baseline (Muhammet) | `The paper credits GPU-vectorized environments for its speed \parencite[Sec.~2.3]{gallici2025pqn}; Mario's emulator cannot use them.` | 14 | −0.05 p | The same claim and citation are in Sec. 6 ("The paper credits its speed to environments that run on the GPU (Sec. 2.3), but the Mario emulator runs on the CPU.") and in Table 4, row 1 |
| B2 | 2 Why this paper for Mario (Selim) | `This matters for a course project, where every condition needs several seeds at a fixed step budget.` | 17 | −0.02 p | The sentence before it already gives the aim (sample efficiency, lower wall-clock time). Context, not a claim |
| B3 | 5 Ablation (Abdou) | `For the variations in \cref{sec:variations}, either arm could win.` | 9 | −0.02 p | Sec. 7's second sentence says the variations "followed the pre-registered two-sided rule on S" |
| B4 | 7.2 Where LayerNorm goes (Selim) | `Our PQN has LayerNorm after its three convolutional layers and the dense layer (\cref{sec:impl}).` | 14 | 0.00 p (in its paragraph) | Sec. 3 states the placement: "after each convolutional layer … and after the dense layer" |
| B5 | 6 Claims vs. reality (Ans) | `The result in the box surprised us most.` | 8 | 0.00 p | Rhetorical. The next sentence starts the explanation |

## If more than 0.06 pages is ever needed

Prose cuts alone will not do it, because the floats set the page breaks before page 8. The options are layout
changes, which are not prose and so not part of this list:
- a smaller figure height;
- moving a table to the top of a page.

Ask Omar before changing either.

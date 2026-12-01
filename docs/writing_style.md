# Writing style for the report

Distilled from Omar's two graded reports (ENGL 102 term report, 2023; ENGL 214 report, 2025). The originals
are not in the repo. Use this guide for every prose section of `report/`, so the report reads in one voice.
When the guide conflicts with the 8-page budget, the budget wins: cut words, never the font.

## The paragraph pattern (the core of the style)

Each body paragraph makes one claim and walks the reader from claim to evidence to meaning:

1. **Topic sentence**: the claim of the paragraph, stated first and plainly.
2. **Mechanism**: one or two sentences on *why*, in plain words ("Since …, …").
3. **Evidence**: a number with its source: a figure, a table, a paper section, or a CSV in `results/`
   ("As Figure 2 shows, …"; "According to Gallici et al. (2025, §5.5), …").
4. **Interpretation**: a sentence that starts "This shows / This suggests / This indicates that …" and links
   the evidence back to the claim.
5. Optional: one closing sentence that ties the paragraph to the section's question.

## Other habits to keep

- **Signposting** between paragraphs: "A first reason …", "Another …", "A further …", "Moreover", "In
  addition", "In contrast", "Therefore".
- **Scope sentence** in the introduction: what the report covers, what it does not, and who it is for.
- **Figures and tables are introduced in the text before they appear** ("As depicted in Table 1, …"). The table
  title goes above the table. A "Note." line under it gives the source.
- **Author–date citations**, with a section or page when it helps: (Gallici et al., 2025, §5.5). Our own results
  are cited by figure, table or file.
- **Terms are glossed on first use** in a short aside, e.g. "λ-returns, a weighted mix of one-step and
  multi-step targets, …".
- **Calibrated hedging**: measured facts are stated plainly; interpretations use "likely", "suggests", "may".
- **Formal and plain**: no slang, no contractions. Use "we" for our own work (the handout's form is "we changed X
  because we observed Y").
- **American spelling** throughout (normalize, behavior, stabilize, analyze, color, modeling). Quotations keep
  their original spelling.

## Habits to drop (they cost space we don't have)

- Fillers: "It is noteworthy that", "Essentially,", "Unfortunately,", "In fact,".
- Saying the claim twice, at the start and again at the end of the same paragraph.
- Sentences over ~30 words: split them.
- Listing many sources one by one for the same point: cite two, then state the point once.

## Example in Omar's own style (ENGL 214, abridged)

> These prominent scams harm the tourism industry, as they lead to substantial financial losses, decrease
> tourist satisfaction, and ultimately result in a decline in tourism revenue. Due to their unfamiliarity with
> local prices, tourists are more likely to accept higher prices than locals. […] When tourists fall victim to
> scams, they often develop a negative perception of the destination in addition to their financial losses
> (Xu et al., 2021, p. 14). […] Without preventative measures, tourist scams will continue to harm the tourism
> industry.

## The same pattern applied to our report (illustration; numbers from step 08a)

> Removing LayerNorm slowed learning but did not destabilize it. Without normalization, the size of each update
> depends on the scale of the features, so learning is noisier. As Figure 2a shows, PQN with LayerNorm cleared
> 1.26 stages per training episode on average over the last 500k steps, against 0.86 without it, and all three
> seed pairs agree. Gradient norms were about three times larger without LayerNorm (Figure 2b), yet the largest
> Q-values stayed near 1,400 in both arms. This suggests that, in Mario at our budget, LayerNorm acts as an aid
> to learning rather than as the guard against divergence that the theory predicts (Gallici et al., 2025, §3).

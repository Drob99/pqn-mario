# Report changes in step 16c (old -> new, by section and owner)

Numbers come only from DATA FREEZE 2 (4c25b89). No existing number changed; audit 361 OK, 24 GIVEN, 0 FAIL.
The abstract, Sec. 8 and the three conclusions are unchanged: no main finding changed.

## Added

| Section (owner) | New text |
|---|---|
| 7.1 (Abderrahmene) | "We then changed λ during training because we observed that both fixed extremes learned worse than 0.65 (post hoc, not pre-registered). A staged schedule, lowering λ from 1 to 0.65 early and to 0 near the end, reached S = 1.01 (0.99–1.04); 0.65 beat it by the same rule. Changing λ moves Q's target, so Q may have to re-fit, and λ near 0 gives more biased targets. Unfinished ramps to a constant 0.65 are not included." |
| Table 3 (Abderrahmene) | Row "Staged λ schedule (post hoc) & S & 1.014 & 1.265 & −0.251 & 3/3 & yes & & B better" (criteria.csv `posthoc_lambda_staged`) |
| Table 3 note | "Rules fixed before the runs." -> "Rules fixed before the runs; the post hoc row uses the same rule." |
| Fig. 3 caption (Ans) | adds "Dotted: the staged λ schedule (post hoc)." |
| Fig. 3a (Ans) | the staged schedule's mean S as a horizontal Gold dotted line, legend "PQN, λ schedule 1 → 0.65 → 0" |

## Changed for accuracy

| Section (owner) | Old | New | Why |
|---|---|---|---|
| 5 (Abderrahmene) | Across our 33 PQN runs, no update produced a non-finite value. | Across our 33 pre-registered PQN runs, … | there are now 36 PQN runs; the 33 stays exact (the 3 post hoc runs also had 0 non-finite updates) |
| 9 (Salim) | After the experiments reported here, we began testing schedules … are not part of this evaluation. | (removed; Sec. 7.1 now reports the schedule) | the item-4a replacement |

## Cuts to stay within 8 pages (8.06 -> 8.00), in the order tried

Fig. 3 sits at the top of page 7 and Eq. 3 near its bottom, so a cut on page 7 moves the page break only once two
lines after Eq. 3 fit on page 7. Each cut below is listed with the body length after it.

| # | Section (owner) | Old | New | Body after |
|---|---|---|---|---|
| 1 | 7.1 | the new paragraph, first version (5 lines) | the shorter version above (4 lines) | 8.06 |
| 2 | 9 | "Our evidence has clear limits." "We draw three conclusions." | removed (topic sentences) | 8.06 |
| 3 | 7.1 | "It sets how far a stage bonus can spread in one update." | removed | 8.06 |
| 4 | 7.2 (Salim) | "Our PQN has LayerNorm after its three convolutional layers and the dense layer (Section 3)." | removed (candidate cut B4; Sec. 3 states it) | 8.06 |
| 5 | 7.1 | "Ramps to a constant 0.65 were unfinished and are not included." | "Unfinished ramps to a constant 0.65 are not included." | 8.04 |
| 6 | 9 | "The speed comparison used different CPU-core allocations for the two methods." | "… used different CPU-core allocations." | |
| 7 | Fig. 3 caption | "The dotted line is the staged λ schedule (post hoc)." | "Dotted: the staged λ schedule (post hoc)." | 8.00 (6 and 7 together) |

No fonts, margins, spacing or figure sizes changed.

## Checks on the new text

- Protected terms kept (λ-return, target, bias, post hoc); no AI-tell words; no em dashes.
- No internal IDs in the PDF (job ids, run paths, commit hashes, step numbers): 0 hits.
- Every new number has a `% src` comment: criteria.csv `posthoc_lambda_staged`, the run's summary.json, and two
  GIVEN items for λ = 0 (the schedule's last knot; the one-step target).

# Step 15 walkthrough: integration, minimal design, readable figures, and why it stopped at 8.04 pages

## Big picture

This step folds the last round of wording into the report: Ans's Sec. 6 update (PR #31), Omar's list of exact
replacements, the team's equal-contribution statement, a color-free text design, and figures that read in
grayscale. Then it runs the final checks. The report must stay at or under 8 pages before the references. Item 9
gave a fixed procedure for an overflow: apply cuts A1-A3, then shrink Fig. 3 by at most 10%, then stop. The body
ended at 8.04 pages, so the step stopped before draft v5, the PR and the merge. Everything is committed on
`omar/step15` and pushed. Nothing is merged.

## 0. Ans's PR first

`check_report_pr.py 31` passed (a)-(e) with Sec. 6 at 304/316 words and the body at 7.99. The tests passed on the
merge result (15/15), and #31 was merged with `--match-head-commit`. Omar's edits went on top. Where both changed
a sentence, Omar's version replaced Ans's, as instructed: Sec. 6's opening, the sentence after the box, the
final-layer paragraph, and Table 4 row 5. Each is listed in `docs/checks/report_changes_15.md`.

## 1. Text replacements and the paper checks

All replacements matched verbatim except four, which Ans had reworded in #31. For those, the intent was applied to
the current sentence. Each new claim about the paper was checked against `docs/papers/PQN.pdf` (PDF pages):
- **Baird's counterexample:** Sec. 5.1 and Fig. 5a, p. 9 ("LayerNorm + ℓ2 can stabilise TD in Baird's
  counterexample … intentionally designed to be provably divergent").
- **ℓ2 in the theory:** p. 7, after Theorem 2 ("we suggest ℓ2-regularisation should be used").
- **Fewer gradient updates:** Sec. 5.2, p. 9 ("12.5M compared to 780k for PQN").
- **Vectorized environments:** the abstract, p. 1 ("parallelised sampling enabled by vectorised environments"),
  and Sec. 2.3, p. 4.
- **LayerNorm improves performance on Atari:** Sec. 5.5, p. 10.
- **λ = 0.65 best on Atari-10:** Sec. 5.5, p. 11.

Two sentences needed a `% src` comment so that the lint and the audit accept them. "ℓ2" contains a digit, so lint
wants a source. "Atari-10" is now a GIVEN number in the audit (22 GIVEN, was 21).

## 2-3. No opening question; course name

Only the abstract opened with a question. It is now a statement of the same length. The course is "CS224
Reinforcement Learning, KAUST" in the subtitle and in all five lecture entries.

## 4. Sec. 8

The text is the team's decision as Omar wrote it. Each area was checked against `git log` and PROJECT_LOG:
- **Matches:**
  - Ans: `make_figures.py` and `palette.py`, first author; Sec. 6 and 7.3.
  - Muhammet: created `eval_heldout.py` and its test in 3da98c4; Sec. 4.
  - Omar: `src/pqn.py`, `src/vec_env.py`, `train_pqn.py`; Sec. 1 and 3.
  - Salim: `test_ln_placement.py`, `activation_norms.py`; Sec. 2, 7.2 and 9.
  - Abdou: sweep runs on KW61144 and `analyse_lambda_sweep.py`; Sec. 5 and 7.1.
- **Does not match:** "λ-return tests". `lambda_returns` and both of its tests (`scripts/test_pqn.py`
  `test_lambda_hand_example`, `test_lambda_zero_is_one_step`) come from Omar's commit f2dc274. None of Abdou's ten
  commits touches a test file.
- **Action:** as asked, this is reported, not changed.

**Layout.** The member lines are one paragraph with a line break after each. As five paragraphs they cost 0.16
pages, because `parskip=half-` adds half a line between paragraphs and that pushed a float.

## 5. Table 4 lines

#31 already put `\hline` between every row.

## 6. Minimal design

Only the color settings changed:
- Headings and captions lose `\color{Slate}`.
- The title rule is black.
- `hyperref` uses `hidelinks`.
- The claim box has a white background and a black 0.4 pt frame.

**Check.** Rendering every page and counting pixels whose RGB channels differ by more than 24 gives 0 on the text
pages. Only pages 4, 5 and 7, which hold the figures, have colored pixels.

## 7. Figures

`report/palette.md` now has one table row per condition: legend label, color, line style and marker.
`scripts/palette.py` copies it, and `test_palette_matches_report` parses the table and compares. The new test
`test_curves_differ_without_color`:
- builds all figures from synthetic logs;
- records the curves of each panel just before `save`;
- asserts that no two labelled curves in a panel share a line style or a marker, and no two bars share a hatch.

A mutant check confirmed it can fail: giving E = 4 the method's solid line made the test fail on Fig. 3c.

**Other changes:**
- `legend_below` keeps the first handle for each label, so Fig. 1 shows the γ = 0.99 curve, not its error bar.
- In Fig. 3c the marker positions are staggered (`markevery=(2i, 5)`).
- Each figure was rendered in color and in grayscale (`gs -sDEVICE=pnggray`), and every curve was checked by eye.
- All text is 8 pt: every `Text` object reports a font size of 8.0, and the PDFs are 16.6 cm wide, the same as
  `\textwidth`.

## 8. References

Sources: a web-fetch agent read arXiv, Crossref, PMLR, OpenAlex, Open Library and GitHub; the local PQN PDF
covered Gallici et al.

| Entry | Cited in | Result |
|---|---|---|
| gallici2025pqn | Sec. 1, 2, 4, 5, 6, 7.1, 7.2, Table 1 | VERIFIED (arXiv authors, title, id; "Published as a conference paper at ICLR 2025" on the PDF) |
| gallici2025code | Sec. 3, Table 1 | VERIFIED (repo README cites the paper with the same authors) |
| ba2016layernorm | Sec. 1 | VERIFIED (arXiv) |
| schulman2017ppo | Sec. 7.3 | VERIFIED (arXiv) |
| kozuno2021peng | Sec. 1, 7.1 | FIXED: PMLR volume 139, pages 5794-5804 added |
| mnih2015dqn | Sec. 1 | FIXED: doi added (19 authors, Nature 518, 529-533 verified on Crossref) |
| vanhasselt2016ddqn | Sec. 1 | FIXED: volume 30, number 1, doi added (Crossref). "Thirtieth" and "van" kept, see below |
| peng1996qlambda | Sec. 1, 7.1 | FIXED: doi added (OpenAlex: Machine Learning 22, 283-290, 1996) |
| sutton2018rl | Sec. 1, 7.1 | VERIFIED authors, title, year, ISBN (Open Library); edition and city not shown by any reachable source |
| lec10, lec11, lec14, lec15 | Sec. 1 | UNVERIFIED (course notes, no public page); course name per Omar |
| lec19 | Sec. 7.3 | UNVERIFIED (same) |

Crossref lists the AAAI venue as the journal name "Proceedings of the AAAI Conference on Artificial Intelligence",
and the first author as "Van Hasselt". The bib keeps the printed proceedings title and the author's own "van".

## 9. Final checks, and the stop

- `audit_numbers.py`: 348 OK, 22 GIVEN, 0 FAIL. `lint_report.py`: 0 .tex problems.
- No undefined references or citations (log and .blg).
- Floats are numbered in text order. Each is first referenced on the page before it appears: Table 1 p. 2 → p. 3,
  Fig. 1 p. 3 → p. 4, Table 2 p. 3 → p. 4, Fig. 2 p. 4 → p. 5, Table 3 p. 4 → p. 5, Table 4 p. 5 → p. 6,
  Fig. 3 p. 6 → p. 7.
- Numbers shared between text and tables agree (e.g. S 1.26 / 0.80 / 0.86, 7.6×, 963 vs. 127); each is audited
  against the same source file.
- hunspell (en_US): only names, cite keys, labels and technical terms.

**Pages, measured by building each state:**

| State | Body |
|---|---|
| All edits, member lines as paragraphs | 8.25 |
| Member lines in one paragraph | 8.09 |
| + A1, A2, A3 | 8.04 |
| + Fig. 3 at 4.5 cm (−10%) | 8.04, reverted |

The overflow is the last two lines of Sec. 9. Shrinking Fig. 3 saved nothing for the same reason as the group-B
cuts in step 14: the floats set the page breaks before page 8, and page 8 is pure text.

**Measured, not applied (O1).** Sec. 8 with the neutral verb said once in the opening sentence ("Each member was
responsible for one area:"), then `Name: area (…)`. Four of the five member lines then fit on one printed line,
and the body is 7.95 pages.

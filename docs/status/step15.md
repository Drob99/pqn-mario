STATUS REPORT — step15
Goal of this step:
  Merge Ans's Sec. 6 update, apply Omar's text edits, the team's Sec. 8, a color-free text design and grayscale-safe
  figures, verify the references, run the final checks, and freeze draft v5 within 8 pages.
  STOPPED at item 9: the body is 8.04 pages after the whole overflow procedure. No v5, no PR, no merge.

What I built:
  PR #31 (Ans) merged first (d42bd00), checker PASS, tests 15/15 on the merge result
  report/main.tex, sections/01,04,05,06,07,07a,07b, tables/claims.tex, tables/hyperparams.tex   Omar's replacements
  report/main.tex                    abstract opens with a statement; course name; black text, hidelinks, plain box
  report/sections/08_contributions.tex   equal-contribution opening + one line per member (team text, unchanged)
  report/sections/07b, 07c, 09       approved cuts A2, A1, A3
  report/sections/04,05,07 captions  describe each legend by line style and marker
  report/references.bib              course name; DOIs / volume / pages added after verification
  report/palette.md, report/palette.tex, scripts/palette.py   one color + line style + marker per condition
  scripts/make_figures.py            full legend names, units, hatched bars, staggered markers, first-handle legend
  tests/test_figures.py              palette table test; new test_curves_differ_without_color
  report/figures/*.pdf               regenerated (deterministic)
  docs/checks/report_changes_15.md, PROJECT_LOG.md, docs/walkthroughs/step15.md

How I verified it:
  check_report_pr.py 31: (a)-(e) PASS, 06_claims 304/316, 7.99 p; test_merge.sh: 15/15 on 9b4f954.
  Paper locators (gs txtwrite of docs/papers/PQN.pdf): Baird Sec. 5.1 + Fig. 5a p. 9; l2 after Theorem 2 p. 7;
    12.5M vs 780k updates Sec. 5.2 p. 9; vectorised environments abstract p. 1 + Sec. 2.3 p. 4; LN Atari Sec. 5.5
    p. 10; lambda = 0.65 Atari-10 p. 11.
  Sec. 8 vs git: matches for Ans, Muhammet, Omar, Salim and Abdou's sweep/analysis; "lambda-return tests" does not
    (scripts/test_pqn.py lambda tests and src/pqn.py lambda_returns: Omar, f2dc274; no Abdou commit touches a test).
  Design: colored-pixel count per page (|max-min channel| > 24): 0 on pages 1-3, 6, 8, 9; only figure pages 4, 5, 7.
  Figures: color + grayscale renders checked by eye; every Text object 8.0 pt; PDFs 16.6 cm wide (= \textwidth);
    test_curves_differ_without_color passes and fails on a mutant (E = 4 given a solid line); two builds identical.
  References: web-fetch agent on arXiv, Crossref, PMLR, OpenAlex, Open Library, GitHub; PQN.pdf header for ICLR.
  Final: 15/15 test files; audit 348 OK, 22 GIVEN, 0 FAIL; lint 0 .tex problems, 1 build problem (8.04 p);
    no undefined refs/citations; floats in text order, each referenced a page before; hunspell: names and terms only.

Results / measurements:
  Body pages (each measured by a build):
    all edits, Sec. 8 as five paragraphs   8.25
    Sec. 8 lines in one paragraph          8.09
    + A1, A2, A3                           8.04
    + Fig. 3 at 4.5 cm (-10%)              8.04  (no gain; reverted to 5.0 cm)
    option O1 (not applied): Sec. 8 "Each member was responsible for one area:" + "Name: area (...)"   7.95
  References: 4 VERIFIED, 4 FIXED (DOIs / volume / pages), sutton2018rl VERIFIED except edition and city,
    5 lecture notes UNVERIFIED (no public source). Full table in docs/walkthroughs/step15.md.
  Sec. 6 opening vs Table 4: Table 4 has 5 rows; empirical rows that held in direction are 1 (speed), 2, 3
    (performance part) and 4, i.e. four; the theoretical parts are row 3 (stability with l2) and row 5. The opening
    "Three empirical findings" matches only if the speed row is counted separately (the next paragraph does that:
    "PQN was also faster").
  Old and new Sec. 8: docs/checks/report_changes_15.md (printed below in chat).

Expected vs. observed:
  Expected the edits to fit after A1-A3: they did not (8.04). Expected a 10% smaller Fig. 3 to save lines: it saved
  none, because the floats set the page breaks before page 8.
  Expected Sec. 8's areas to match git: four of five fully; Abdou's "lambda-return tests" does not.

Surprises / risks:
  - Five separate member paragraphs cost 0.16 pages through float movement, not through their own lines.
  - The AI-assistance sentence ("can explain the parts they own") is narrower than the new opening ("each can
    explain the full code"). Kept as instructed.
  - The branch is pushed but not merged; main still has draft v4 (7.99 p, before these edits).

Questions for Omar:
  1. Page budget: apply O1 (same content, verb once in the opening sentence; 7.95 p)? Or name another cut.
  2. Abdou's line says "lambda-return tests", which Omar wrote (f2dc274). Keep, or drop those words?
  3. Sec. 6 opening: keep "Three empirical findings" (speed counted separately), or "Four"?
  4. AI sentence: keep "the parts they own", or end it "… can explain all of it" to match the opening?

Suggested next step: apply Omar's answers on omar/step15, rebuild, then save v5, PR, test the merge result, merge.
Walkthrough: docs/walkthroughs/step15.md

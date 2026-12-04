STATUS REPORT — step15b
Goal of this step:
  Apply Omar's answers to the step-15 questions, bring the body to 8 pages or less, freeze draft v5, and merge.

What I built:
  report/sections/08_contributions.tex   O1 form; Abdou's line without "lambda-return tests"; AI sentence ends
                                         "can explain all of it"; all five lines one printed line each
  report/sections/06_claims.tex          "Four empirical findings held in direction."; "also" removed from the
                                         speed paragraph (it counted speed a second time)
  report/draft/report_draft_v5.pdf       draft v5 (7.93 pages before the references, 9 PDF pages)
  docs/checks/report_changes_15.md       step-15b section (old -> new by section and owner)
  PROJECT_LOG.md, docs/walkthroughs/step15b.md

How I verified it:
  latexmk; lint_report.py: body 7.93 pages, 0 .tex problems, 0 build/PDF problems.
  audit_numbers.py --worktree: 348 OK, 22 GIVEN, 0 FAIL. main.log: 0 "undefined".
  Sec. 8 rendered text (gs txtwrite, page 8): five member lines, one printed line each.
  Colored pixels per page of v5: only pages 4, 5, 7 (figures); 0 on text pages.
  15/15 test files on the committed branch and on the merge result (test_merge.sh).

Results / measurements:
  Body pages: 8.04 (step 15) -> 7.97 (answers 1-4) -> 7.93 (uniform "Sec. N" refs, one line per member).
  Names (Sec. 8 -> git author): Abdou Ben Romdhane -> "Abdou Ben Romdhane"; Ans Rehman -> "ans-rehman";
    Muhammet Annayev -> "Muhammet Annayev" (+1 commit "Muhammet"); Omar Bahaeldin Abdalla -> "Omar Bahaeldin
    Abdalla" (+1 commit "Omar"); Salim Ksous -> "Salim Ksous" (team writes "Selim").
  References: 5 lecture entries VERIFIED (local lecture PDFs, Omar); sutton2018rl VERIFIED (2nd ed., MIT Press,
    Cambridge, MA, 2018; already so in the bib); with step 15: all 14 entries verified or fixed.
  PDF: https://github.com/Drob99/pqn-mario/blob/main/report/draft/report_draft_v5.pdf

Expected vs. observed:
  Expected O1 to give 7.95 (step-15 measurement): 7.97 after answers 1-4, then 7.93 once every member line fit on
  one printed line.
  Expected test_check_report_pr to pass: it failed before the commit, because it edits a copy of HEAD (8.04 p).
  After the commit it passed.

Surprises / risks:
  - Omar's line had no code item; "PQN learner" was added so all five lines have the same shape. Omar should
    confirm the wording.
  - Margin: 0.07 pages (about 3 lines on page 8). Group-B cuts (docs/checks/candidate_cuts.md) still apply for
    edits before page 8.

Questions for Omar:
  1. Confirm the five names (git spells "Salim Ksous"; the team writes "Selim").
  2. Confirm "PQN learner" in your Sec. 8 line.

Suggested next step: members confirm their Sec. 8 lines and names; then the final freeze and submission check.
Walkthrough: docs/walkthroughs/step15b.md

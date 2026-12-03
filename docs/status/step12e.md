STATUS REPORT — step12e
Goal of this step:
  One command per report PR that says whether it is safe to merge (own files only, no number changed, word cap,
  lint, <= 8 pages), and a number audit for Friday. No prose change, no data change.

What I built:
  scripts/audit_numbers.py        every number in report/ checked against the value its "% src:" comment cites,
                                  read at a git revision, after the text's rounding; prints the exempt rules
  scripts/check_report_pr.py      checks (a)-(e) on the git merge-tree result of a PR (or --head/--author for a
                                  local branch); prints login -> name -> member; merges nothing
  tests/test_audit_numbers.py     number formats; one correct, one wrong, one unsourced number
  tests/test_check_report_pr.py   fake commits: one word (PASS), wrong owner (a), changed number (b), over cap (c)
  report/**/*.tex                 107 "% src:" comments rewritten into the checkable format (comments only)
  slurm/eval_heldout.sbatch       --array=0-39 (40 tasks); comment: held-out evaluation frozen, never rerun
  scripts/build_diagnostics.py    docstring lists ddqn_g099 (docstring only)
  docs/walkthroughs/step12e.md, PROJECT_LOG.md

How I verified it:
  python scripts/audit_numbers.py (at HEAD)  -> AUDIT: 342 OK, 21 GIVEN (check by hand), 0 FAIL; 20 notes
  Comments only: every rewritten line asserted to keep its text before "%"; git diff ce8185b -- report:
    14 files, 107 insertions, 107 deletions. Build of HEAD: PDF text (gs txtwrite) byte-identical to
    report/draft/report_draft_v2.pdf; lint_report 0 .tex, 0 build/PDF problems.
  Fake local branch fake/step12e-one-word (04_results "trained" -> "learned", as Muhammet), with the build:
    (a) PASS (b) PASS, 363 numbers (c) PASS 393/393 (d) PASS 0 problems (e) PASS 7.77 pages -> SAFE TO MERGE.
    Same branch as Abdou: (a) FAIL "not Abdou's file". Number 1.26 -> 1.27: (b) FAIL "audit FAIL ... 1.27" and
    '"1.26" was on main 1 more time(s)'. Branch deleted afterwards.
  python scripts/check_report_pr.py 20 --no-build: mapping printed (AbdouBRGit -> Abdou, Drob99 -> Omar,
    MuhammetAnnayev -> Muhammet, Selimks-sn -> Selim, ans-rehman -> Ans).
  Tests: 15/15 test files pass (2 new).

Results / measurements:
  Audit of the current draft: 363 numbers; 342 OK, 21 GIVEN, 0 FAIL. Nothing left unparsed: every cited
    csv/json/text file and column resolves.
  GIVEN (by hand): paper values in Table 0 (128, 32, 2, 32 ... 0.001, 10%), 50x (abstract), 0.65 (Sec. 5.5),
    reward clip [-1, 1] (authors' code), x <= 50 threshold, "1 environment" for DDQN, 2 x 2 design, ddof = 1.
  Exempt rules (printed by the script): stage names; refs/citations/URLs; locators (Sec., Eq., Thm., Lemma, Fig.,
    Table, Ch., App., Alg., Assumption, Variation + number); LaTeX lengths and column counts; notation subscripts;
    "3 seeds" / "3 seed pairs" / "last 500k"; claims-table row numbers.
  PR #21 (Ans, open; not merged), checked against current main: (a) PASS, (c) PASS 314/316 and 155/156,
    (d) PASS, (e) PASS 7.77 pages, no number lost; (b) FAIL only because main still has the old comment format.

Expected vs. observed:
  Every number of the draft passes: yes (0 FAIL), after rewriting the comments; no prose touched.

Surprises / risks:
  - PR #21 will conflict with this step in report/sections/06_claims.tex, 07c_epochs.tex and tables/claims.tex:
    Ans reworded lines whose comments this step rewrote. Resolution per line: Ans's prose + this step's comment,
    then rerun check_report_pr.py 21. Members who have not started should branch from main after this merges.
  - The word caps equal the 12d counts, so a section can reword but not grow (04_results is exactly at 393).
  - Whole numbers ("1", "3") agree with many values; the source column shows the closest one (Table 1 "± 1" is
    labelled config.gamma 0.99; its real source, the std 0.58, is also on that line). The audit checks values,
    not whether a comment cites the right value.
  - check_report_pr needs gh (already logged in) for PR mode and TeX Live for (d)/(e); run it inside an allocation.

Questions for Omar:
  Merge order for PR #21: resolve its conflicts myself (Ans's prose kept, comments from 12e), or ask Ans to rebase?

Suggested next step: run check_report_pr.py on each member PR tonight; resolve #21's comment conflicts first.
Walkthrough: docs/walkthroughs/step12e.md

STATUS REPORT — step13a
Goal of this step:
  Verify 12e, merge the members' report PRs that pass the checker, fix lecture citations, check the report against
  the handout and the theory, and freeze draft v3.

What I built:
  tests/test_check_report_pr.py           (PR #26) fake edits use a word that occurs once in 04_results, not a fixed phrase
  report/references.bib                   lecture notes with the course title; uncited Lectures 16-18, 20 removed
  report/sections/01_summary.tex, 07c_epochs.tex   citation keys only (DQN L14; Double DQN L14+L15; PPO L19)
  README.md                               added "Reproducing the report", "Retraining every condition", pqn_net path;
                                          "— draft" dropped from the title
  docs/checks/handout_compliance.md       one row per handout requirement -> where -> PASS/FAIL
  docs/checks/theory_compliance.md        every theoretical statement -> source -> overclaim?; fixes proposed, not applied
  report/draft/report_draft_v3.pdf, PROJECT_LOG.md, docs/walkthroughs/step13a.md

How I verified it:
  scontrol: job 57046920, EndTime 2026-12-05T21:49:06. git fetch: main == origin/main (af4bdd4); every local branch on
    origin except scratch-pr3-merge (old local scratch merge). Nothing lost.
  12e: all deliverables on main; 15/15 test files pass; audit 342 OK, 21 GIVEN, 0 FAIL.
  check_report_pr.py on af4bdd4: #21, #23, #24 SAFE TO MERGE; #25 (d) lint FAIL.
  Tests on each merge result (scratch worktree, origin/main + PR): #24 first 14/15 (test fixture phrase reworded by
    #24) -> test fixed in #26 -> 15/15 for #26, #24, #21, #23. Merged with --match-head-commit, checker rerun after
    each merge, main checkout fast-forwarded after each.
  #25 fix applied to a local copy: (a)-(e) PASS, 7.86 pages -> comment posted with the exact line.
  Citations: PDF text (gs txtwrite) of this branch vs main, word diff: only citation labels and reference entries.
  Fresh clone of this branch: export_data --unpack, analyze_conditions, build_diagnostics, make_figures:
    criteria.csv and run_hardware.csv unchanged; Figs. 1-3 render pixel-identically (bytes differ only in CreationDate);
    diagnostics.csv differs in the 7th significant digit (float32); summary.csv rebuilt byte-identical by the 12c call.
  Final: latexmk OK; audit_numbers 342 OK, 21 GIVEN, 0 FAIL; lint_report 0 .tex, 0 build/PDF problems.

Results / measurements:
  PR    author    checker                          action
  #26   Omar      (test only) 15/15 tests            merged
  #24   Muhammet  PASS, 375/393 words, 7.77 p         merged
  #21   Ans       PASS, 313/316 and 155/156, 7.77 p   merged
  #23   Selim     PASS, 09_limitations 169/169, 7.86 p merged
  #25   Abdou     (d) lint FAIL (07a_lambda l.5)      commented, not merged
  Draft v3: 7.84 pages before the references (9 PDF pages with references).
  PDF: https://github.com/Drob99/pqn-mario/blob/main/report/draft/report_draft_v3.pdf
  Handout: all PASS except repository visibility PRIVATE (the TA needs access).
  Theory: 2 missing (deadly triad as run, Sec. 1; 5,000,192 vs 5,000,000, Sec. 3), 1 partial (held-out protocol,
    Sec. 4), 1 not stated (no importance sampling, 7a), 4 nits.

Expected vs. observed:
  Expected #21 to conflict (12e): it merged cleanly. Expected all PRs to pass: #25 fails one lint line.
  Expected the checker test to be stable: it depended on 04_results prose and broke on #24.

Surprises / risks:
  - The repo is private. Without access the TA cannot see the code the report links.
  - PR #25 also drops "we observed" from 7a's first sentence. The handout asks for "we changed X because we observed Y".
  - summarize_heldout.py with defaults silently drops ddqn_g099 and the role column; make_figures.py then stops.
    The README gives the right call. A script fix (step 14) would be cleaner.
  - 09_limitations and 04_results are at or near their word caps: the proposed theory fixes in member sections need
    words cut elsewhere.

Questions for Omar:
  1. Make the repo public, or add the TA as collaborator? (gh repo edit / settings: not done here.)
  2. Apply the theory fixes in your own Sec. 1 and Sec. 3 (wording in docs/checks/theory_compliance.md), and
     forward items 2, 6 and the nits to Abdou, Muhammet and Ans?
  3. Ask Abdou to keep "because we observed that ..." in 7a when he pushes the lint fix?

Suggested next step: apply the approved theory fixes, merge #25 after Abdou's fix, then step 13b (number audit of the
  21 GIVEN items) on the integrated PDF.
Walkthrough: docs/walkthroughs/step13a.md
Commit:                  1590442

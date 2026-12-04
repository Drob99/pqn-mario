STATUS REPORT — step16b
Goal of this step:
  Freeze: decide on muhammet/changing-lambda, fix the title block, build the final submission PDF, merge, tag
  v1.0-submission, and check the public download.

What I built:
  report/main.tex                   names in the given order; repo URL in the title block (footnote removed);
                                    pdftitle and pdfauthor
  report/sections/09_limitations.tex  one sentence on the preliminary lambda-schedule runs (no numbers)
  report/CS224_PQN_Mario_Report.pdf the final report
  README.md                         first paragraph links to the final PDF
  PROJECT_LOG.md, docs/walkthroughs/step16b.md

How I verified it:
  Branch: git log main..25b930e (4 commits, Muhammet Annayev, 12-04 17:42-22:37); git diff --stat main...25b930e:
    src/pqn.py, scripts/train_pqn.py, scripts/export_data.py, scripts/test_pqn.py, results/*.html,
    results/data/lambda_decay/, runs/lambda_decay/, slurm/ -> not merged.
  latexmk; lint_report.py 0 .tex, 0 build/PDF problems; audit 348 OK, 22 GIVEN, 0 FAIL; main.log 0 "undefined".
  Title page text (gs txtwrite): title, course line, five names, repo URL. PDF /Title and /Author present.
  Tests: 15/15 test files. Merge-result tests and the public download are in the chat checklist.

Results / measurements:
  report/CS224_PQN_Mario_Report.pdf: 656,674 bytes; 7.95 pages before the references, 9 PDF pages;
    sha256 c4731c29398e05683de6e50c828d3ee42bc2eed22b621b8f2f7fddca9a7b02dd.
  Branch decision: not merged; it changes src/ and result-producing scripts and adds results outside
    results/exploratory/ (data freeze).

Expected vs. observed:
  Expected the Sec. 9 sentence to fit: yes (7.93 -> 7.95 with the footnote removed).

Surprises / risks:
  - Muhammet's branch holds finished lambda-schedule runs; they stay out of the report and the data freeze.

Questions for Omar:
  None.

Suggested next step: step 16c, the presentation (Muhammet's lambda-schedule runs can go there).
Walkthrough: docs/walkthroughs/step16b.md

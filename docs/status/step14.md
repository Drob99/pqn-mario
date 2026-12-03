STATUS REPORT — step14
Goal of this step:
  Fix the status-report practice, make the figure PDFs byte-reproducible, check the environment against the lock
  file, prepare (not apply) cuts for the 7.99-page report, and confirm how verify.py was used.

What I built:
  docs/status/step13a.md, step13b.md   Commit lines added (1590442, e99881c); both reports printed in full in chat
  scripts/make_figures.py              savefig(..., metadata={'CreationDate': None}) for the PDFs (one line + comment)
  tests/test_figures.py                test_pdfs_deterministic: two builds byte-identical, no /CreationDate
  report/figures/*.pdf                 regenerated (only the date line removed)
  report/draft/report_draft_v4.pdf     rebuilt (embeds the new figure bytes; text and pixels unchanged)
  docs/checks/candidate_cuts.md        8 measured candidate cuts by section and owner (3 on page 8, 5 earlier)
  PROJECT_LOG.md, docs/walkthroughs/step14.md
  memory: status-file-always (full report in chat + identical file; no summary instead)

How I verified it:
  Status files: every CLAUDE.md field present on main (grep per field).
  python tests/test_figures.py -> passed test_pdfs_deterministic, FIGURE_TESTS_OK.
  make_figures.py run twice -> 3/3 PDFs byte-identical. Vs committed: gs txtwrite text identical, gs png16m 150 dpi
    pixels identical, 40 bytes smaller each; strings diff: only "/CreationDate (D:20261203104113+03'00')" removed.
    (pdftotext is not installed on Ibex; Ghostscript used.)
  latexmk: report text and 80-dpi pixels identical to the committed v4 on all 9 pages; 7.99 pages before references.
  uv pip freeze --python .venv/bin/python vs requirements.lock.txt: 47 vs 47 lines, diff empty (venv has no pip).
  Cuts: each built alone and cumulatively in a scratch worktree; body from lint_report.py.
  verify.py: starter/verify.py -> play_game -> make_env(start='1-1', one_stage=False); verify_output.txt
    (STAGES CLEARED: 2, GAME SCORE: 40050) committed in 8a7f74f, after SUBMISSION FIXED at 920b0df. Not run.
  Final: 15/15 test files; audit 348 OK, 21 GIVEN, 0 FAIL; lint 0 .tex, 0 build/PDF problems.

Results / measurements:
  Figures: byte-identical rebuilds; visual and text unchanged; report 9 PDF pages, 7.99 before references.
  Environment: identical to requirements.lock.txt (47 packages).
  Cuts (body pages, measured):
    A1 7.3 (Ans)    "\Cref{fig:variations}c shows the three settings ..."     9 words  7.97
    A2 7.2 (Selim)  "The activation diagnostic may explain ..."               9 words  7.97
    A3 9 (Selim)    "Future work could test more held-out stages ..."        20 words  7.97
    A1+A2+A3 (with the two short Sec. 9 sentences, which save nothing) -> 7.93
    B1-B5 (Sec. 4 Muhammet, 2 Selim, 5 Abdou, 7.2 Selim, 6 Ans): 0.00 pages each and together (floats absorb them).
  verify.py: plays 1-1 onward until game over or 8-4 (would enter 2-1 after 1-4); ran once (12a B4); cleared 1-1
    and 1-2 only, so it never reached 2-1.

Expected vs. observed:
  Expected the figure fix to change only metadata: yes (text, pixels, page count unchanged).
  Expected any 10-20-word cut to save about a line: only on page 8; earlier cuts save nothing because of floats.

Surprises / risks:
  - Only page-8 prose cuts reduce the page count, by 0.02 per line; the most prose cuts can give is about 0.06 pages.
    Anything bigger needs a layout change (figure height, float placement), which needs Omar's approval.
  - results/figures/*.png previews stay untracked (written by make_figures.py; not in this step's files).

Questions for Omar:
  1. Should the owners pre-approve group A (A1-A3) on Friday, so they can be applied at once if an edit overflows?

Suggested next step: Friday review of report_changes_13b.md and candidate_cuts.md by the owners, then the freeze.
Walkthrough: docs/walkthroughs/step14.md

# Step 12d — draft cleanup before the team revises

## Big picture

Step 12c produced a first full draft. Before five people edit it, three things had to be made safe: (1) Sec. 1 must
not claim more than the paper's theorems; (2) every frozen file must be reproducible from the scripts as committed,
not from one-off runtime tweaks; (3) the team needs page slack and a lint they can rerun on Friday.

## Files in reading order

- **docs/checks/theorem_wording.md.** The exact statements of Theorems 1 and 2 (PQN.pdf pp. 5–6), Eq. 5 and Eq. 9,
  every stated assumption, next to our sentences. Key correction: Theorem 1 says "if the TD stability criterion holds
  (the Jacobian of the expected TD update is negative definite), TD converges". The two "instability" terms are a
  decomposition of that criterion, not the theorem. Theorem 2 regularizes both w and M.
- **report/sections/01_summary.tex.** Rewritten only where v1 overclaimed.
- **scripts/export_data.py, eval_heldout.py, build_diagnostics.py.** One list entry each. Why the regeneration check
  matters: if a clone runs the committed scripts and gets different bytes, the freeze is not reproducible.
  `tests/test_ddqn_g099_lists.py` checks the entry and what each script does with it on temp folders (export packs the
  file; eval_heldout picks final.pt only even when step_*.pt files exist; diagnostics lists it for checkpoints and
  hardware but not for PQN train logs).
- **report/references.bib.** Lectures as "Lecture N"; the authors' code as `gallici2025code`, cited for values that
  are in the code but not in the paper's Table 5.
- **report/tables/heldout.tex.** Mean ± std (ddof = 1) as pre-registered; the spread is in Fig. 1b.
- **report/main.tex: \posmark.** pdfTeX's `\pdfsavepos` records where on the page a point lands at shipout;
  `\pdflastypos` is its height above the page bottom. Written to the .aux with the text-block top and height, it
  gives position = (page − 1) + (top − y) / height, in pages. One mark before each section and one after the last.
- **scripts/lint_report.py.** `lint_lines` checks one file's lines (tokens, spelling, contractions, sentence length,
  "% src" per line with a digit); `lint_build` checks the LaTeX log, biber log and the PDF text (ghostscript);
  `page_table` prints words and pages per section file and flags a body over 8 pages. `tests/test_lint_report.py`
  checks each catch, each allowed case, and the page arithmetic.

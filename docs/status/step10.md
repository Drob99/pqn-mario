STATUS REPORT — step10
Goal of this step:
  A report skeleton in report/ so five people can write in parallel: one file per owner, planned sizes for
  every figure/table/section, palette, fonts, citations, build setup; page count with placeholders <= 8.

What I built:
  docs/writing_style.md (step10-0, 26c1fcc); local CLAUDE.md: "Report prose follows docs/writing_style.md."
  report/main.tex            KOMA scrartcl 11pt A4, margins 2.2 cm, Libertinus (serif+mono+math), Slate titlesec
                             headings with thin rules, float fractions, claimbox, \prose, \figslot, biblatex
                             author-date, hyperref+cleveref, title block with course, 5 names, repo link; no TOC
  report/palette.md, palette.tex   9 colours (one line each) + line styles
  report/sections/*.tex      01..09 + 07a/07b/07c, one per owner, header comment (owner, budget, floats),
                             owner's bullets from docs/report_plan.md, draft space sized to budget
  report/tables/{hyperparams,heldout,criteria,claims}.tex   tabular-only placeholders in the planned shape
  report/figures/README.md   figure slots fig1_results / fig2_ablation / fig3_variations (5.5 / 5 / 5 cm)
  report/refs.bib            PQN, DQN, Double DQN, LayerNorm, Sutton & Barto, Machado et al.
  report/latexmkrc, report/.gitignore (build/, build.log); PROJECT_LOG.md; docs/walkthroughs/step10.md

How I verified it:
  which latexmk pdflatex biber -> none on PATH; module avail -> texlive/2022 (loaded, nothing installed):
    pdfTeX 3.141592653-2.6-1.40.24, biber 2.18, latexmk; kpsewhich finds libertinus, XCharter, KOMA, titlesec,
    tcolorbox, biblatex, cleveref, booktabs
  cd report && latexmk -> exit 0, "Output written on build/main.pdf (9 pages)"; 0 overfull boxes,
    0 undefined refs; biber: no warnings
  Rendered every page (gs -r50 + montage) and looked at them; page 8 at 70 dpi: §9 ends on page 8;
    gs txtwrite page 9 -> starts "References"
  Fixes after looking: orphan headings (box -> plain paragraphs), draft lines 1.5x too tall (parskip),
    blank page 1 (title spacing via \titlehead), half-empty float page (float fractions), 2 overfull lines
  git diff --stat 0caf77d -- starter/ -> empty

Results / measurements:
  Fonts: Libertinus (serif, mono, math). Page count with placeholders: body 8 pages, references on page 9.
  LaTeX table numbers: Table 1 = plan's Table 0 (hyperparams), 2 = held-out, 3 = criteria, 4 = claims.

Expected vs. observed (verdicts):
  Target <= 8 pages before references: met, with a few lines spare on page 8, so the budgets are tight.

Surprises / risks:
  - incoming/report_plan.md was identical to the committed one: no rule 9 in either. Not re-committed.
  - refs.bib gaps: Double DQN AAAI booktitle/pages, and Machado et al. pages/issue (AAAI and DBLP pages block
    automated reads). Please add them from the publisher pages on your Mac.
  - KOMA warns about titlesec (it prefers its own heading commands); output checked, kept as asked.
  - The plan numbers tables 0-3; LaTeX numbers them 1-4. Sections refer to tables with \cref, so text stays right.
  - Placeholder names: first names only; each member adds their full name.

Questions for Omar:
  1. Rule 9 of report_plan.md: which file has it? The copy you put in incoming/ ends at rule 8.

Suggested next step: Omar step 11, Selim's LN-placement PR review and the variation-2 runs.
Walkthrough:             docs/walkthroughs/step10.md

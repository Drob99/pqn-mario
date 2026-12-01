STATUS REPORT — step10c
Goal of this step:
  Update docs (American spelling, rule 9), switch report/ to American spelling, complete two references,
  add report/README.md; recompile within 8 pages.

What I built:
  docs/writing_style.md, docs/report_plan.md (step10c-0, 9061ed4); docs/tasks/*.md replaced (ignored, chmod 600)
  report/main.tex      babel american; cleveref capitalize; comments color/gray
  report/palette.md    colour -> color (x2)
  report/refs.bib      Double DQN: AAAI 30(1), 2094-2100, doi 10.1609/aaai.v30i1.10295; Machado: pp. 523-562
  report/README.md     build on Ibex / laptop / Overleaf; one file per owner; budgets are hard caps
  docs/walkthroughs/step10c.md

How I verified it:
  cmp incoming vs docs: abdou/ans/selim tasks changed, muhammet/omar same; report_plan + rule 9 + \cref note;
    writing_style British -> American
  grep (two passes) for British forms in report/*.tex, sections, tables, palette.md, figures/README.md ->
    6 changes (table in walkthrough); afterwards grep for colour|grey|british|capitalise (excl. WarmGrey) -> none
  kpsewhich cleveref.sty: \DeclareOption{capitalise} and {capitalize} both exist
  bash -lc 'module load texlive/2022; which latexmk biber pdflatex' -> all three found
  cd report && latexmk -C && latexmk -> exit 0, 9 pages; overfull 0; undefined 0; biber: no WARN/ERROR;
    log "Language: american"; page 9 text starts "References"; page 8 contains §9
  sacct 56893916: tasks 0-8 started <= 01:51:34, 9-11 PENDING -> none started on the uncommitted tree
  git diff --stat 0caf77d -- starter/ -> empty

Results / measurements:
  Body 8 pages with placeholders; references on page 9.
  Words changed: colour->color (main.tex comment, palette.md x2), grey->gray (main.tex comment),
  british->american (babel option + comment), capitalise->capitalize (cleveref option).

Expected vs. observed (verdicts):
  As planned.

Surprises / risks:
  - The report had almost no British prose yet (only bullets from the plan); the members' prose will need
    the same check at the step-13 audit.
  - WarmGrey kept as a color name (fixed in the palette spec and read by Ans's test).
  - biblatex sorts "van Hasselt" under H ("Hasselt, H. van"), its default; say if you want "van Hasselt" (useprefix).
  - No PROJECT_LOG entry: this step was limited to report/ and docs/.

Questions for Omar:
  1. Sort van Hasselt under V instead of H (biblatex useprefix=true)?

Suggested next step: Omar step 11, Selim's LN-placement PR and the variation-2 runs.
Walkthrough:             docs/walkthroughs/step10c.md

FOLLOW-UP (Omar approved Q1)
  report/main.tex: biblatex useprefix=true; sections/04_results.tex draft bullet: \textcite{vanhasselt2016ddqn}
  latexmk -C && latexmk -> exit 0, 9 pages (body 8, references p. 9); overfull 0; undefined 0; biber 0 WARN/ERROR
  rendered page 3: "the Double DQN of van Hasselt et al. (2016)"; reference list: entry sorted under V,
    printed "Van Hasselt, H., A. Guez, and D. Silver (2016)" (biblatex capitalizes the prefix at the start of an entry)
  PROJECT_LOG.md: step10c entry added
  Questions for Omar: keep "Van" capitalized at the start of the reference entry (biblatex default), or force
    lowercase "van Hasselt, H." there too?

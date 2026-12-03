# Report

The CS224 project report: at most 8 pages before the references. Plan, owners and budgets:
`docs/report_plan.md`. Writing style: `docs/writing_style.md` (American spelling).

## Build

**On Ibex** (inside an allocation, never on a login node):

```sh
module load texlive/2022
cd report
latexmk          # pdfLaTeX + biber; the PDF is build/main.pdf
latexmk -c       # remove build files
```

If `latexmk` is still not found after `module load`, prepend the module's binary folder by hand:
`export PATH=/sw/rl9c/texlive/2022/rl9_binary/install-tl-20221109/bin/x86_64-linux:$PATH`.

**On a laptop:** install MacTeX (macOS) or TeX Live (Linux/Windows), then run `cd report && latexmk`.
Or upload the whole `report/` folder to Overleaf and choose pdfLaTeX; Overleaf runs biber by itself.

## Rules

- **One file per owner.** Every section is in `sections/`, and the first line of each file names its
  owner. Edit only your own file; ask Omar for anything else (`main.tex`, the preamble, someone
  else's section).
- **Budgets are hard caps.** Each file's header gives its page budget. The gray dotted draft space
  shows it, so the page count is already realistic. Over budget? Cut words; never shrink the font,
  the margins or the spacing.
- **Tables:** `tables/*.tex` hold only the `tabular`; the caption lives in the section file. Refer to
  tables and figures by label with `\cref{tab:...}` / `\cref{fig:...}`, never by number.
- **Figures:** Ans's script writes `figures/<name>.pdf`. Until then a box of the planned size stands
  in its place.
- **Citations:** `\parencite[Sec.~5.5]{gallici2025pqn}` gives "(Gallici et al., 2025, Sec. 5.5)". Keys are in
  `references.bib`; only the works listed there may be cited.

# Report palette

One line per color use: `Name #RRGGBB use`. The first word of `use` is the role, and the role sets the
line style (see Line styles); a color may appear on two lines. `report/palette.tex` defines the same names
for LaTeX, and Ans's `scripts/palette.py` tests against this file. Change a color here and in `palette.tex` together.

Ink #2E3440 text
Slate #4C6A92 headings, links
Sage #7FA38A method (pqn)
DustyRose #C48B8B ablation (pqn_noln)
WarmGrey #8C8C8C baseline (ddqn)
WarmGrey #8C8C8C ablation line style, supplementary baseline ddqn with γ = 0.99 (ddqn_g099)
Ochre #C9A66B variation 1, λ sweep (pqn_lambda*)
Plum #8E7BA6 variation 2, LN placement (pqn_ln_dense, pqn_ln_conv)
Teal #6A9FA0 variation 3, epochs (pqn_epochs2, pqn_epochs4)
Sand #F5F1E8 box backgrounds (claimbox)

## Line styles

method solid
ablation dashed
baseline dotted
variations dash-dot

`ddqn_g099` is the same method as `ddqn` (same color) with one changed setting, so it takes the dashed
line of the ablation role and marker x.

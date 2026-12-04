# Report palette

The report text is black (step 15: minimal design, no color in the text). Color is used only in the figures.
`scripts/palette.py` copies this file, and `tests/test_figures.py` checks that the two still match.
`report/palette.tex` defines the same color names for LaTeX. Change a color here and in `palette.tex` together.

## Colors

One line per color: `Name #RRGGBB use`. The colors are dark enough to stand out on white, and their hues differ.

Ink #000000 text in the figures, the random-policy line (Fig. 1b)
Green #1B7837 method (pqn)
Red #B2182B ablation (pqn_noln)
DarkGrey #404040 baseline (ddqn)
LightGrey #8C8C8C supplementary baseline (ddqn_g099)
Gold #B8860B variation 1, λ sweep (pqn_lambda*)
Purple #762A83 variation 2, LayerNorm placement (pqn_ln_conv, pqn_ln_dense)
Orange #D95F02 variation 3, epochs (pqn_epochs2)
Blue #2166AC variation 3, epochs (pqn_epochs4)

## Conditions

Every condition has its own color, line style and marker. Within one panel no two curves share a line style or
a marker, so each curve can be told apart in grayscale. Legends use the label column.

| condition | legend label | color | line | marker |
|---|---|---|---|---|
| `pqn` | PQN (method) | Green | solid | o |
| `pqn_noln` | PQN without LayerNorm | Red | dashed | s |
| `ddqn` | DDQN (baseline) | DarkGrey | dotted | ^ |
| `ddqn_g099` | DDQN, γ = 0.99 | LightGrey | dashed | x |
| `pqn_lambda0` | PQN, λ = 0 | Gold | dash-dot | v |
| `pqn_lambda035` | PQN, λ = 0.35 | Gold | dash-dot | < |
| `pqn_lambda050` | PQN, λ = 0.5 | Gold | dash-dot | > |
| `pqn_lambda090` | PQN, λ = 0.9 | Gold | dash-dot | D |
| `pqn_lambda100` | PQN, λ = 1 | Gold | dash-dot | P |
| `pqn_ln_conv` | PQN, LayerNorm in conv. layers only | Purple | dash-dot | D |
| `pqn_ln_dense` | PQN, LayerNorm in dense layer only | Purple | dash-dot | P |
| `pqn_epochs2` | PQN, E = 2 epochs | Orange | dash-dot | v |
| `pqn_epochs4` | PQN, E = 4 epochs | Blue | dashed | D |
| `pqn_lambda_staged` | PQN, λ schedule 1 → 0.65 → 0 | Gold | dotted | * |

## Where each figure draws them

- Fig. 1a: `pqn` (solid, o), `ddqn` (dotted, ^), `ddqn_g099` (dashed, x).
- Fig. 1b: the same three, plus the random policy as a thin black dash-dot line without markers.
- Fig. 2: `pqn` (solid, o), `pqn_noln` (dashed, s).
- Fig. 3a: one λ-sweep curve (Gold, dash-dot, diamonds), a large open circle at PQN's λ = 0.65, and the staged
  λ schedule's mean S as a horizontal Gold dotted line (a schedule has no single λ; the marker is unused).
- Fig. 3b: bars, each with its own hatch: none = dots, conv. only = `//`, dense only = `\\`, all layers = plain.
- Fig. 3c: `pqn` relabelled "PQN (method), E = 8 epochs" (solid, o), `pqn_epochs2` (dash-dot, v),
  `pqn_epochs4` (dashed, D).

"""Colors and line styles of the report figures: one entry per condition id (docs/conditions.md).

Why: every figure must draw a condition the same way, so the reader can follow `pqn` from Fig. 1 to Fig. 3.
report/palette.md is the single source of truth (Omar, PR #2 review): the names, hex values and line styles
below are copied from it, and tests/test_figures.py checks that they still match. Within a variation all arms
share one color and the dash-dot line, so the marker tells the arms apart (and keeps them readable in
grayscale).
"""

# report/palette.md, "Name #RRGGBB use" lines.
PALETTE = {
    'Ink': '#2E3440', 'Slate': '#4C6A92', 'Sage': '#7FA38A', 'DustyRose': '#C48B8B', 'WarmGrey': '#8C8C8C',
    'Ochre': '#C9A66B', 'Plum': '#8E7BA6', 'Teal': '#6A9FA0', 'Sand': '#F5F1E8',
}

# report/palette.md, "Line styles" section, as matplotlib line styles.
LINESTYLE = {'method': '-', 'ablation': '--', 'baseline': ':', 'variations': '-.', 'supplementary': '--'}

# condition id -> (label in legends, color, linestyle, marker)
STYLE = {
    'pqn':           ('PQN (method)',           PALETTE['Sage'],      LINESTYLE['method'],     'o'),
    'pqn_noln':      ('PQN without LayerNorm',  PALETTE['DustyRose'], LINESTYLE['ablation'],   's'),
    'ddqn':          ('DDQN (baseline)',        PALETTE['WarmGrey'],  LINESTYLE['baseline'],   '^'),
    'ddqn_g099':     (r'DDQN, $\gamma$ = 0.99',  PALETTE['WarmGrey'],  LINESTYLE['supplementary'], '^'),
    'pqn_lambda0':   (r'$\lambda$ = 0',         PALETTE['Ochre'],     LINESTYLE['variations'], 'v'),
    'pqn_lambda035': (r'$\lambda$ = 0.35',      PALETTE['Ochre'],     LINESTYLE['variations'], '<'),
    'pqn_lambda050': (r'$\lambda$ = 0.5',       PALETTE['Ochre'],     LINESTYLE['variations'], '>'),
    'pqn_lambda090': (r'$\lambda$ = 0.9',       PALETTE['Ochre'],     LINESTYLE['variations'], 'D'),
    'pqn_lambda100': (r'$\lambda$ = 1',         PALETTE['Ochre'],     LINESTYLE['variations'], 'P'),
    'pqn_ln_conv':   ('LN in convs only',       PALETTE['Plum'],      LINESTYLE['variations'], 'D'),
    'pqn_ln_dense':  ('LN at dense layer only', PALETTE['Plum'],      LINESTYLE['variations'], 'P'),
    'pqn_epochs2':   ('E = 2',                  PALETTE['Teal'],      LINESTYLE['variations'], 'o'),
    'pqn_epochs4':   ('E = 4',                  PALETTE['Teal'],      LINESTYLE['variations'], 's'),
}

# Drawn with an open (unfilled) marker: a variant of a method keeps the method's color and marker shape (Omar).
OPEN_MARKER = {'ddqn_g099'}

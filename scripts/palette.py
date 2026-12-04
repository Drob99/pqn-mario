"""Colors, line styles, markers and legend labels of the report figures: one entry per condition id
(docs/conditions.md).

Why: every figure must draw a condition the same way, so the reader can follow `pqn` from Fig. 1 to Fig. 3.
report/palette.md is the single source of truth (Omar, PR #2 review): the names, hex values, line styles and
markers below are copied from it, and tests/test_figures.py checks that they still match. Step 15: each
condition has its own line style and marker within a panel, so every curve can be told apart in grayscale.
"""

# report/palette.md, "Colors" section.
PALETTE = {
    'Ink': '#000000', 'Green': '#1B7837', 'Red': '#B2182B', 'DarkGrey': '#404040', 'LightGrey': '#8C8C8C',
    'Gold': '#B8860B', 'Purple': '#762A83', 'Orange': '#D95F02', 'Blue': '#2166AC',
}

# condition id -> (label in legends, color, linestyle, marker); report/palette.md, "Conditions" table.
STYLE = {
    'pqn':           ('PQN (method)',                        PALETTE['Green'],     '-',  'o'),
    'pqn_noln':      ('PQN without LayerNorm',               PALETTE['Red'],       '--', 's'),
    'ddqn':          ('DDQN (baseline)',                     PALETTE['DarkGrey'],  ':',  '^'),
    'ddqn_g099':     (r'DDQN, $\gamma$ = 0.99',              PALETTE['LightGrey'], '--', 'x'),
    'pqn_lambda0':   (r'PQN, $\lambda$ = 0',                 PALETTE['Gold'],      '-.', 'v'),
    'pqn_lambda035': (r'PQN, $\lambda$ = 0.35',              PALETTE['Gold'],      '-.', '<'),
    'pqn_lambda050': (r'PQN, $\lambda$ = 0.5',               PALETTE['Gold'],      '-.', '>'),
    'pqn_lambda090': (r'PQN, $\lambda$ = 0.9',               PALETTE['Gold'],      '-.', 'D'),
    'pqn_lambda100': (r'PQN, $\lambda$ = 1',                 PALETTE['Gold'],      '-.', 'P'),
    'pqn_ln_conv':   ('PQN, LayerNorm in conv. layers only', PALETTE['Purple'],    '-.', 'D'),
    'pqn_ln_dense':  ('PQN, LayerNorm in dense layer only',  PALETTE['Purple'],    '-.', 'P'),
    'pqn_epochs2':   ('PQN, E = 2 epochs',                   PALETTE['Orange'],    '-.', 'v'),
    'pqn_epochs4':   ('PQN, E = 4 epochs',                   PALETTE['Blue'],      '--', 'D'),
}

# Fig. 1b's reference line (the random policy): thin, black, dash-dot, no marker.
RANDOM_STYLE = {'color': PALETTE['Ink'], 'ls': '-.', 'lw': 0.8}

# Fig. 3b: one hatch per LayerNorm-placement bar, so the bars differ in grayscale too.
HATCH = {'pqn_noln': '..', 'pqn_ln_conv': '//', 'pqn_ln_dense': '\\\\', 'pqn': ''}

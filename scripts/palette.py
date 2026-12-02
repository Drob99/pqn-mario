"""Colors and line styles of the report figures: one entry per condition id (docs/conditions.md).

Why: every figure must draw a condition the same way, so the reader can follow `pqn` from Fig. 1 to Fig. 3.
The colors are the figures4papers house palette (github.com/ChenLiu-1996/figures4papers), the NeurIPS/ICLR
figure convention Ans follows: blue for the proposed method, red for the contrast (ablation), grey for the
baseline, the accent colors for the variations. Line style and marker carry the condition as well as color,
so the figures still read in grayscale and for color-blind readers.
"""

# figures4papers PALETTE (references/api.md of the skill), plus its neutral grey for text and the baseline.
PALETTE = {
    'blue_main': '#0F4D92', 'blue_secondary': '#3775BA',
    'green_1': '#DDF3DE', 'green_2': '#AADCA9', 'green_3': '#8BCF8B',
    'red_1': '#F6CFCB', 'red_2': '#E9A6A1', 'red_strong': '#B64342',
    'neutral': '#CFCECE', 'highlight': '#FFD700',
    'teal': '#42949E', 'violet': '#9A4D8E',
    'grey_dark': '#767676', 'ink': '#272727',
}

# condition id -> (label in legends, color, linestyle, marker)
STYLE = {
    'pqn':           ('PQN (method)',             PALETTE['blue_main'],  '-',  'o'),
    'pqn_noln':      ('PQN without LayerNorm',    PALETTE['red_strong'], '--', 's'),
    'ddqn':          ('DDQN (baseline)',          PALETTE['grey_dark'],  ':',  '^'),
    'pqn_lambda0':   (r'$\lambda$ = 0',           PALETTE['violet'],     '-.', 'v'),
    'pqn_lambda035': (r'$\lambda$ = 0.35',        PALETTE['violet'],     '-.', '<'),
    'pqn_lambda050': (r'$\lambda$ = 0.5',         PALETTE['violet'],     '-.', '>'),
    'pqn_lambda090': (r'$\lambda$ = 0.9',         PALETTE['violet'],     '-.', 'D'),
    'pqn_lambda100': (r'$\lambda$ = 1',           PALETTE['violet'],     '-.', 'P'),
    'pqn_ln_conv':   ('LN in convs only',         PALETTE['green_3'],    '--', 'D'),
    'pqn_ln_dense':  ('LN at dense layer only',   PALETTE['green_3'],    '-.', 'P'),
    'pqn_epochs2':   ('E = 2',                    PALETTE['teal'],       '-.', 'o'),
    'pqn_epochs4':   ('E = 4',                    PALETTE['teal'],       '-.', 's'),
}

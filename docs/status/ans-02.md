STATUS REPORT — ans-02
Goal of this step:       Figure pipeline: one script that rebuilds Fig. 1-3 from results/data, with a check table and tests.
What I built:
  scripts/palette.py        figure palette (figures4papers / NeurIPS-ICLR convention) and one style per condition id
  scripts/make_figures.py   loads the exports, draws fig1/fig2/fig3 (PDF + 300 dpi PNG), prints and enforces the check table
  tests/test_figures.py     style table vs docs/conditions.md; full run on a synthetic CSV (incl. Fig. 3c path)
  report/figures/fig{1,2,3}_*.pdf, results/figures/fig{1,2,3}_*.png   drafts from the data on main
How I verified it:
  PYTHONPATH="starter;." python scripts/make_figures.py   (about 4 s; font used: arial.ttf)
    condition  seed  last window S  final S  reference  ok
    pqn          0      1.3188      1.2404    1.2404    yes
    pqn          1      1.3290      1.2826    1.2826    yes
    pqn          2      1.3290      1.2706    1.2706    yes
    pqn_noln     0      0.8757      0.8922    0.8922    yes
    pqn_noln     1      0.8703      0.8616    0.8616    yes
    pqn_noln     2      0.9714      0.8323    0.8323    yes
  PYTHONPATH="starter;." python tests/test_figures.py  -> FIGURE_TESTS_OK (a wrong reference raises ValueError)
  Preview with Abdou's and Selim's branch exports in a scratch folder (not committed): Fig. 3a/3b drawn;
    all 12 lambda-sweep final S values equal Abdou's lambda_sweep_scores.csv to 4 decimals.
  I looked at every PNG; fixed the panel letters overlapping the y label, the "4 x 10^1" log ticks and the
    clipped Fig. 3 y labels.
  git diff --stat 0caf77d -- starter/  -> empty
Results / measurements:  Fig. 2 complete. Fig. 1a has pqn only (ddqn not exported). Fig. 1b, 3a, 3b and 3c are
                         "data pending" on main.
Expected vs. observed:   Expected Fig. 2a to match step 08a's plot; it does (LN-on ~1.25 at the end, LN-off ~0.85).
                         Gradient norm without LN ~3x higher, as 08a's medians (30 vs 10).
Surprises / risks:
  - Style departs from ans.md on purpose: sans-serif font and the figures4papers palette, because Ans follows
    NeurIPS/ICLR figure conventions. The palette test therefore checks the style table, not report/palette.md.
  - make_figures.py is 241 lines, a bit over the ~200-line step guideline.
  - Fig. 3c's code path is tested only on synthetic data until var_epochs is exported.
Questions for Omar:
  1. OK with the NeurIPS/ICLR figure style (sans font, blue/red/grey palette)? Should report/palette.md follow?
  2. Please export cand5m_ddqn, var_lambda/lam0 and var_epochs/{e2,e4}, and merge Abdou's and Selim's exports.
Suggested next step:     ans-03, the claims table draft (Thu 12:00).
Walkthrough:             docs/walkthroughs/ans-02.md

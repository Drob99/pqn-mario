# Step 12c — data freeze and the first full report draft

## Big picture

Until this step, two things were missing for the report: the supplementary baseline (DDQN with γ = 0.99) and one
frozen set of data files that every number in the report could point to. Step 12c adds the last runs, fixes the data
at one commit (the **data freeze**, 83384c9), and only then writes the report, so no number in the PDF can come from
anything later.

## Part D — data

1. **Job check (D0–D1).** `sacct` shows all three ddqn_g099 tasks COMPLETED with exit 0. Each run's `summary.json`
   says 5,000,000 env steps, γ = 0.99, and 0 guard events (no training episode reached 2-1).
2. **Export.** `scripts/export_data.py` packs each `episodes.csv` as `.csv.gz` with `mtime=0`, so re-exporting gives
   the same bytes. Its EXPERIMENTS tuple does not list ddqn_g099, so we called its `export()` with that tuple replaced
   at runtime, instead of editing the script.
3. **Held-out evaluation (D2).** Preregistration §k says: final checkpoint only, with the §d protocol (K = 10 episodes,
   the fixed no-op starts, 2-1 with `shaped=False`). We ran `eval_heldout.py`'s own functions, one thread per worker,
   exactly once. All 30 episodes stopped at x ≈ 40 after 2,005 steps: the agent stands still until the game clock
   kills Mario. This is reported, never used to choose anything.
4. **summary.csv.** Built with `summarize_heldout.summarize()` from both per-episode files, plus a `role` column
   (`main`, or `supplementary` for ddqn_g099).
5. **criteria.csv (D3).** `analyze_conditions.py` applies the pre-registered rules. Every verdict equals the dry runs.
6. **Diagnostics (D4).** `build_diagnostics.py`'s condition lists stop before ddqn_g099 by design; we extended them
   at runtime. Old rows did not change.
7. **Fig. 1b (D5).** `heldout_curves()` reads `summary.csv`, groups rows by condition and seed, and asserts that all
   seeds were evaluated at the same checkpoint steps, so the mean over seeds is taken at matching points.
   `heldout_panel()` draws the mean with a min–max band, a point with a min–max bar for final-only conditions, and the
   random policy as a horizontal line. `tests/test_figures.py::test_fig1b_heldout` checks each of these on a
   synthetic `summary.csv`.

## Part W — the draft

- **Structure** follows `docs/report_plan.md`: nine sections, each in its own file, four tables, three figures.
- **Voice** follows `docs/writing_style.md`: claim → why → evidence with its source → "This shows / suggests …".
- **Traceability.** One sentence per source line; every line with a number ends in a LaTeX comment
  `% src: <file> <row/column>`. Comments never reach the PDF.
- **Course framing.** §1 introduces Q-learning (Sutton & Barto, Sec. 6.5), the deadly triad (Sec. 11.3), DQN's two
  patches and Double DQN, then PQN's Theorems 1 and 2 in words, Eq. 5 and Algorithm 1. §7.1 gives the λ-return
  (Peng's Q(λ)); §7.3 links epochs to PPO.
- **Lint** (a script kept outside the repo, because scripts/ was not in this step's files; run on every build): internal tokens, British spellings, contractions,
  sentences over 30 words, digits without a `% src` comment, undefined references, overfull boxes. Stage names
  (1-1, 2-1) and display math are exempt from the digit check.

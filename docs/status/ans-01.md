STATUS REPORT — ans-01
Goal of this step:       Plan the figure pipeline: environment, input inventory, the definition of S, fonts, the ans-02 design. No code.
What I built:            docs/walkthroughs/ans-01.md (the plan); docs/status/ans-01.md (this report). .venv/ (git-ignored).
How I verified it:
  - py -3.14 -m venv .venv; pip install numpy==2.3.5 matplotlib==3.11.2; torch==2.14.1 from the CPU index
    -> imports print "3.14.5 2.3.5 3.11.2 2.14.1+cpu"
  - Header and row count of every CSV in results/ (gzip + readline): 56 .csv.gz + 3 smoke CSVs; table in the walkthrough
  - Recomputed the final S (episodes ending in (E-500k, E]) from results/data/cand5m_pqn with numpy:
      pqn      1.2404 / 1.2826 / 1.2706  (811 / 789 / 787 episodes)
      pqn_noln 0.8922 / 0.8616 / 0.8323
    -> equals step 08a to 4 decimals
  - Wall-clock: steps_per_s in updates.csv is cumulative (src/pqn.py:258); 5,000,192 / 996.2 = 5019 s = summary.json wall_clock_s (pqn seed 0)
  - matplotlib font_manager: no Libertinus, no XCharter; DejaVu Serif, Times New Roman, Georgia, Cambria found
  - git diff --stat 0caf77d -- starter/  -> empty
Results / measurements:  On main, only pqn and pqn_noln are exported. ans-02 can draw Fig. 2 fully and pqn alone in Fig. 1a.
                         ddqn, lam0 and var_epochs are not exported anywhere; lam035-100 and var_lnplace sit on unmerged branches.
Expected vs. observed:   Expected that the 08b exports cover all finished runs; observed that only cand5m_pqn is exported among the report conditions.
Surprises / risks:
  - Fig. 1a without ddqn and Fig. 3c without var_epochs cannot be drafted by Wed 18:00 unless Omar re-runs export_data.py
    (cand5m_ddqn is already listed; var_epochs and var_lambda/lam0 must be added to EXPERIMENTS).
  - The figures fall back to DejaVu Serif, which does not match the report's Libertinus.
  - Python 3.14 locally instead of the pinned 3.13 (not installed).
  - Style: the group palette and serif font are kept over my figure skill's palette and sans font (reasons in the walkthrough, §4).
Questions for Omar:
  1. Can you export cand5m_ddqn, var_lambda/lam0 and var_epochs/{e2,e4} to main today, so the 18:00 drafts include ddqn and the epochs?
  2. OK to install the Libertinus OTF fonts locally (no Python dependency) so the figures match the report?
  3. Where should the PNG previews live: results/figures/ (tracked) or a git-ignored folder?
  4. PROJECT_LOG.md: should I append an ans-NN entry per step, or is it yours only?
Suggested next step:     ans-02b (update-count test, due Wed 14:00), then ans-02.
Walkthrough:             docs/walkthroughs/ans-01.md

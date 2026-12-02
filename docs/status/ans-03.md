STATUS REPORT — ans-03
Goal of this step:       Draft Table 3 (report/tables/claims.tex): 8 claims, each checked against the paper and the repo.
What I built:            report/tables/claims.tex (changed: the placeholder was replaced by 8 rows, each with a source comment);
                         docs/walkthroughs/ans-03.md (where each number comes from)
How I verified it:
  - Paper side: arXiv 2407.04811 v6 (HTML), quotes and sections checked for all 8 claims.
  - Repo side: every number traced to summary.json, PROJECT_LOG steps 02b/03b/07b/08a or results/smoke/*.md (table in the walkthrough).
  - cd report && latexmk -pdf main.tex -> builds; 0 errors; 0 overfull boxes; Table 3 is about 0.55 page (page 6).
  - git diff --stat 0caf77d -- starter/ -> empty
Results / measurements:  Rows 1-5 and 8 filled; rows 6-7 "pending" until criteria.csv exists.
Expected vs. observed:   Expected the task file's 8 items to hold as written. Three needed correction after reading the paper:
                         row 3 (Fig. 5a is Baird's counterexample, not Atari), row 5 (clipping is in the code, not the paper text),
                         row 7 (the paper claims no "final-layer LN only is enough").
Surprises / risks:
  - Row 1's DDQN speed comes from 1M runs and a benchmark; the 5M cand5m_ddqn speed is not in the repo yet.
  - Row 2 uses the 1M smoke evidence; the 5M matched comparison (Fig. 1a) waits for the cand5m_ddqn export.
  - Filling rows 6-7 will likely push the table past 0.6 page; shorten in ans-05.
Questions for Omar:      In docs/status/ans-changes.md, "Open questions for Omar" (Q1-Q6).
Suggested next step:     ans-04 after the Thu 15:30 / 16:30 data drops (final figures, rows 6-7).
Walkthrough:             docs/walkthroughs/ans-03.md

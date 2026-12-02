STATUS REPORT — step10b
Goal of this step:
  Export the official Ibex runs (ddqn 56840882, pqn_lambda0 56868178, λ sweep 56893916, epochs 56875247) to
  results/data/ in the step-08b format, commit their summary.json, update docs/conditions.md (statuses +
  replications), push; PR text for muhammet/eval-heldout. No S, no comparison, no verdict, no plots.

What I built:
  scripts/export_data.py      EXPERIMENTS += 'var_lambda', 'var_epochs' (cand5m_ddqn already present); nothing else
  results/data/**             45 new .csv.gz (cand5m_ddqn 3, var_lambda 30, var_epochs 12)
  runs/**/summary.json        24 official summaries (cand5m_ddqn 3, var_lambda 15, var_epochs 6)
  docs/conditions.md          statuses "done ... exported (10b)"; reported-runs decision; replications table
  PROJECT_LOG.md, docs/walkthroughs/step10b.md, this report

How I verified it:
  Completion check (scratchpad script, read-only): 24 runs, 0 failing. Steps 5,000,192 (PQN) / 5,000,000 (DDQN),
    final.pt present, stopped_nonfinite_at null, 0 non-finite rows in updates.csv, 0 guard events.
  sacct -j 56840882,56868178,56875247,56893916 -X -> 24/24 COMPLETED, ExitCode 0:0
  python scripts/export_data.py -> 101 files written; git status: 0 modified (56 old files byte-identical), 45 new
  zcat <gz> | cmp - runs/<csv> for all 45 -> 0 mismatches
  git add -n runs/{cand5m_ddqn,var_lambda,var_epochs} -> 24 paths, all summary.json; git check-ignore final.pt -> ignored
  git diff --stat 0caf77d -- starter/ -> empty

Results / measurements (file, data rows excluding header, bytes):
  results/data/cand5m_ddqn/{0,1,2}/episodes.csv.gz         10494 / 10238 / 10469 rows   120547 / 118043 / 120131 B
  results/data/var_epochs/e2/{0,1,2}/episodes.csv.gz       12502 / 12434 / 12577        137636 / 136531 / 136983
  results/data/var_epochs/e2/{0,1,2}/updates.csv.gz         9766 each                   613682 / 615291 / 615656
  results/data/var_epochs/e4/{0,1,2}/episodes.csv.gz       11757 / 12700 / 11997        131932 / 139778 / 133889
  results/data/var_epochs/e4/{0,1,2}/updates.csv.gz         9766 each                   617261 / 619031 / 617134
  results/data/var_lambda/lam0/{0,1,2}/episodes.csv.gz     17753 / 17477 / 18484        177700 / 174730 / 183769
  results/data/var_lambda/lam0/{0,1,2}/updates.csv.gz       9766 each                   618411 / 618999 / 618943
  results/data/var_lambda/lam035/{0,1,2}/episodes.csv.gz   12365 / 12490 / 12876        135964 / 137790 / 141147
  results/data/var_lambda/lam035/{0,1,2}/updates.csv.gz     9766 each                   617664 / 617446 / 618621
  results/data/var_lambda/lam050/{0,1,2}/episodes.csv.gz   11925 / 12098 / 12192        132597 / 134594 / 135254
  results/data/var_lambda/lam050/{0,1,2}/updates.csv.gz     9766 each                   618175 / 618535 / 619152
  results/data/var_lambda/lam090/{0,1,2}/episodes.csv.gz   11691 / 11773 / 11641        132779 / 134245 / 132582
  results/data/var_lambda/lam090/{0,1,2}/updates.csv.gz     9766 each                   616513 / 616455 / 616673
  results/data/var_lambda/lam100/{0,1,2}/episodes.csv.gz   17974 / 16212 / 18896        194641 / 176411 / 197280
  results/data/var_lambda/lam100/{0,1,2}/updates.csv.gz     9766 each                   620930 / 613712 / 614989
  New: 45 files, 16,460,226 bytes. results/data/ total: 24,539,287 bytes (101 files).
  (DDQN has no updates.csv; 9,766 updates = 5,000,192 / 512.)

Expected vs. observed (verdicts):
  Expected all 24 official runs complete and the old exports unchanged: observed. No verdicts computed (by design).

Surprises / risks:
  - abdou/analysis gained 2 commits at 13:09-13:10 (5a5010f merge of main, 0efdb4a "export Experiment B λ-sweep
    logs"): Muhammet's replication (job 56891603, commit 560ede3) is now at the OFFICIAL paths
    results/data/var_lambda/lam{035,050,090,100}/** and runs/var_lambda/**/summary.json, as is Abdou's on
    abdou/lambda-sweep. Both now conflict (add/add) with main; they must move to results/replication/ before merging.
  - Recorded git_commit in summaries is end-of-run HEAD for runs started before step 09 (cand5m_ddqn 151e3d5,
    lam0 and epochs cdf534f); see docs/history_commit_map.txt and the step 09 provenance note.
  - gh is not installed on Ibex, so the PR was not opened: URL and body are in the chat report.

Questions for Omar:
  None.

Suggested next step: merge round (Ans PRs #1-#3, replications moved, Selim's switch) after reviewing each.
Walkthrough:             docs/walkthroughs/step10b.md

STATUS REPORT — step12b
Goal of this step:
  Everything that does not need ddqn_g099: GitHub sweep; self-contained submission package (+ interface check);
  merge #9 via a new PR; held-out final.pt label fix (no re-run); run_hardware.csv + Table 3 row-1 ratios;
  activation norms + diagnostics.csv; ddqn_g099 status.

Before anything: squeue -> nothing of ours PENDING (allocation 56786990 RUNNING, 18 h left; ddqn_g099 56941287_0-2
  RUNNING). All compute on cn509-07-l (allocation 56786990).

0. GitHub sweep since 12a (last check 01:18):
   Nothing new. gh pr list / branches / issues / repo event feed: last event = #15 merged 22:18:49Z (01:18 local);
   no pushes after it; #9 head still dad7f5f; comments: #9 Ans 19:33Z and mine 22:10Z (both before 12a ended);
   #10: 0 comments, 0 reviews, 0 inline comments (no comment from Abdou on #10 found); no issues.
   Action needed: none beyond items 1-2.

1. Submission package:
   submission/pqn_net.py = cp src/pqn_net.py (cmp: identical). tests/test_submission_package.py: byte identity +
   a drifted temp copy is rejected; appending '# drift' to the real copy -> AssertionError; restored -> OK.
   Interface check, clean folder (starter mario_env/ddqn/agent/train/verify/README/pretrained.pt/wheels, then
   submission/* on top, so our agent.py replaces the starter's), PYTHONPATH unset:
     agent, pqn_net, ddqn, mario_env all imported from the clean folder; no other import missing.
     final.pt sha256 f5ff00a5...9bc0 (= 12a); load_policy('final.pt') -> 8 actions; act(zeros) -> 6 (int);
     100-step 1-1 episode: 100 steps, return 1124.0, x_pos 1184, stage 1-1. INTERFACE_CHECK_OK. verify.py not run.

2. #9: branch omar/merge-ans-final-figures from main 2d62fb5; git merge --no-ff origin/ans/final-figures (dad7f5f)
   -> 9684894 (clean; Ans's 4 commits, his authorship; diff vs main: his 5 files). 11/11 test files on it.
   PR #16 MERGEABLE/CLEAN -> gh pr merge 16 --merge --match-head-commit 9684894f... -> 49b52f9 (contains dad7f5f).
   Comment on #9 links #16. Close: GitHub already shows #9 MERGED (its head is in main), so "can't be closed".
   ans/final-figures untouched (ls-remote: dad7f5f).

3. Held-out label: summarize_heldout.py: final.pt -> total_env_steps from <run>/summary.json (error if missing);
   test_final_env_steps_from_summary (5000000 -> 5000192; step_N kept; missing summary.json fails).
   summary.csv regenerated from heldout_2-1.csv (sha256 unchanged): 151 rows; 30 changed (final.pt rows,
   10 conditions x 3 seeds), only checkpoint_env_steps 5000000 -> 5000192. No episode re-run.

4. results/run_hardware.csv: 36 runs (pqn, pqn_noln, ddqn, λ 0/0.35/0.5/0.9/1, E 2/4, ln_dense, ln_conv x 3 seeds).
   GPU from sacct AllocTRES (not in summary.json): v100 for all 36.
   Table 3 row 1:  pqn  996.2 / 1029.6 / 864.4 (mean 963.4)   ddqn 130.6 / 124.4 / 125.5 (mean 126.8) env steps/s
     ratio of seed means pqn/ddqn = 7.60; slowest pqn / fastest ddqn = 864.4/130.6 = 6.62;
     fastest pqn / slowest ddqn = 1029.6/124.4 = 8.28.
   Same GPU type (V100) for pqn and ddqn: no flag. But CPUs differ: PQN 12 CPUs (16 envs), DDQN 4 CPUs (1 env).

5. Diagnostics: scripts/build_diagnostics.py + tests/test_build_diagnostics.py (4 tests, BUILD_DIAGNOSTICS_TESTS_OK).
   Batch: 256 obs, uniform random policy, actions np.random.default_rng(0), 128 on 1-1 + 128 on 1-2,
   make_env(start=level, one_stage=True), every 8th frame, prev_action = the action that produced the frame;
   assert world-stage == level on every step (never 2-1); sha256 2b03063bdd9c383d... (same on every build).
   results/analysis/diagnostics.csv: 207 rows = 132 train_log (11 PQN conditions x 3 seeds x 4 metrics) +
   75 final_ckpt (5 conditions x 3 seeds x (4 layers + q_abs_max)). nonfinite_updates = 0 in all 33 PQN runs.
   act_norm_mean (pre-LN), seed 0/1/2:
     pqn       conv1 16.4/16.8/16.6  conv3 58.0/55.5/61.6  dense 109.0/92.9/103.3
     pqn_noln  conv1  6.7/6.5/6.4    conv3 15.8/19.2/15.7  dense 132.2/131.3/117.7
     ln_dense  conv1  6.8/6.8/6.6    conv3 30.5/24.6/27.7  dense 432.9/444.6/426.6
     ln_conv   conv1 16.2/16.2/16.9  conv3 28.2/26.7/32.6  dense 131.1/144.8/124.7
     ddqn      conv1 15.7/16.2/17.0  conv3 46.3/51.7/47.9  dense 1072.4/1044.6/1020.2
   q_abs_max on the batch (raw units): PQN arms 1092-1199; ddqn 117-120 (γ 0.9 bound 120).

6. ddqn_g099 (56941287) at 04:03: 3/3 RUNNING (V100, 4 CPUs); 4,488,590 / 4,386,270 / 4,079,149 env steps;
   0.43-0.46M/h -> ETA ~05:10 / ~05:25 / ~06:10. Not exported.

7. PRs: #16 (above). Step PR omar/step12b: hash and merge in the chat report. Full suite on the branch:
   13/13 test files pass. git diff --stat 0caf77d -- starter/ -> empty; this step touches no src/, starter/, config.

Expected vs. observed:
  - Submission folder self-contained with pqn_net.py: yes, and nothing else is needed.
  - Label fix touches only final.pt rows of the summary: yes (30 rows, one column).
  - Table 3 row 1 inside 12a's "5-11x" claim range: 7.6x (6.6-8.3).

Surprises / risks:
  - The Abdou comment on #10 you mentioned does not exist on GitHub (0 comments/reviews); maybe elsewhere.
  - diagnostics.csv q_abs_max (final_ckpt) first came out in scaled units for PQN (75 vs DDQN 118); fixed to raw
    units (÷ reward_scale) before committing, with a test.
  - Speed ratio compares methods as run (12 vs 4 CPUs), not identical hardware.
  - run_hardware.csv is built by scripts/build_diagnostics.py (the one builder this step's file list allows).
  - This status file was not in the step's file list; saved per CLAUDE.md.

Questions for Omar:
  None.

Suggested next step: step 12c after ddqn_g099 completes (~06:10): COMPLETED checks, export, regenerate
  diagnostics.csv + run_hardware.csv with ddqn_g099, criteria.csv.
Walkthrough: docs/walkthroughs/step12b.md

STATUS REPORT — step12a
Goal of this step:
  Part A: fix the submission by rule §a before anything touches 2-1 (two ablation rows + metric column,
  var_lnplace export, submission/agent.py reads the architecture from the checkpoint, final.pt).
  Part B (only after the gate): the held-out 2-1 evaluation, once, plus verify.py once; never used to choose.
  Part C: merge round (#8, #9), Abdou's and Muhammet's replications into results/replication/, ddqn_g099 state.

Merges on main (all merge commits, pinned with --match-head-commit, tests on each merge result):
  #11 omar/step12a            221f02f -> 920b0df   Part A       SUBMISSION FIXED AT 920b0df
  #12 omar/step12a-heldout    8a7f74f -> 99b6e10   Part B
  #8  ans/claims-answers      fc191cc -> 1df992c   Part C1
  #9  ans/final-figures       dad7f5f    NOT merged (GitHub: conflicting; commented, see C1)
  #13 omar/replication-abdou  17a439f -> 74bd10a   Part C2
  #14 omar/replication-muhammet a16fe3e -> bd66e26 Part C3
  This report, walkthrough and log: omar/step12a-docs (hash in the chat report).
  git diff --stat 0caf77d -- starter/ -> empty.

====================================================================================================
PART A — submission (no 2-1 anywhere in Part A)
====================================================================================================
Before anything: squeue -> nothing PENDING (56786990 interactive, ddqn_g099 56941287_0-2 RUNNING).
All compute in allocation 56786990 (cn509-07-l, 8 CPUs).

A0. scripts/analyze_conditions.py: two ablation rows and a `metric` column (after prereg_section).
    | comparison    | metric          | prereg_section                                                           |
    | ablation_ln   | clear_share_1-1 | PROJECT_LOG 07c (bd48de8)  — primary row for §5                          |
    | ablation_ln_S | S               | PROJECT_LOG 07c-amend (f3a7998): amendment 4 min after the first 5M run started, before any result |
    All other rows: metric S. 1-1 clear share = analyse_cand5m.facts 'clear share (last 500k, mean of 5 windows)'.
    tests/test_analyze_conditions.py: new test_two_ablation_rows (both rows, their metric and section; a case
    where S separates the arms but the clear share does not) -> 6/6, ANALYZE_CONDITIONS_TESTS_OK.
    Also (Ans N7): explicit UTF-8 for every read/write. Reproduced first: under LC_ALL=en_US.iso885915 the
    pre-fix write_csv raises UnicodeEncodeError on 'λ'; after the fix it writes. No criteria.csv committed.

A1. var_lnplace export with scripts/export_data.py's export() (EXPERIMENTS set to ('var_lnplace',) in
    memory; the file is unchanged), into results/data/var_lnplace/{ln_dense,ln_conv}/{0,1,2}/, as var_epochs:
    12 files episodes/updates.csv.gz (126–619 KB, none > 5 MB), same file set as var_epochs, decompressed
    byte-identical to runs/. Plus runs/var_lnplace/*/summary.json (6), as committed for var_epochs in 10b.
    All 6 runs: 5,000,192 env steps, nonfinite none, guard events 0, placement dense/conv.
    S per seed (official) next to Selim's replication, descriptive only:
    | condition | seed 0 (off / Selim / diff)  | seed 1                      | seed 2                      | mean off / Selim |
    | ln_dense  | 1.0887 / 1.1119 / -0.0232    | 1.0920 / 0.9532 / +0.1388   | 1.1915 / 1.1838 / +0.0077   | 1.1241 / 1.0830  |
    | ln_conv   | 0.8817 / 0.8973 / -0.0156    | 0.8368 / 0.8647 / -0.0279   | 0.8796 / 0.8319 / +0.0477   | 0.8660 / 0.8646  |
    Dry run of analyze_conditions.py (to job tmp; not committed):
    | comparison        | metric | arm mean | ref mean | diff     | pairs | (a)  | (b)  | f        | verdict |
    | ablation_ln       | cs 1-1 | 0.935157 | 0.806336 | +0.128820 | 3    | True | True | -        | LN-on > LN-off |
    | ablation_ln_S     | S      | 1.264576 | 0.862028 | +0.402548 | 3    | True | True | -        | LN-on > LN-off |
    | var2_gap_ln_dense | S      | 1.124083 | 0.862028 |          |       |      |      | 0.650991 | partial |
    | var2_gap_ln_conv  | S      | 0.866029 | 0.862028 |          |       |      |      | 0.009940 | does not deliver the gain |
    | var2_08a_ln_dense | S      | 1.124083 | 0.862028 | +0.262055 | 3    | True | True | -        | pqn_ln_dense > pqn_noln |
    Other rows unchanged from 11i; suppl_ddqn_g099: data pending.
    Against the §c prediction: "dense f >= 0.75" NOT met (partial, f = 0.651); "conv f <= 0.25" met.

A2. submission/agent.py reads use_layernorm and placement from the checkpoint's saved config (agent_cfg);
    no default fills a missing field: a DDQN config (no use_layernorm) is the starter net; a PQN config
    written before the placement field means 'all'/'none' by use_layernorm (as src/pqn_net). Strict load.
    tests/test_submission_agent.py: all 33 PQN finals (pqn, pqn_noln, ln_dense, ln_conv, λ 0/0.35/0.5/0.9/1,
    E 2/4; seeds 0-2): strict load through submission/agent.py; Q on a fixed batch of 8 observations vs
    src/pqn.load_checkpoint's network (CPU): max |dQ| = 0.0 for every condition (< 1e-6). DDQN finals vs
    the starter's load_agent: equal. Negative: ln_conv weights with placement 'dense' -> RuntimeError
    (strict load_state_dict). SUBMISSION_AGENT_TESTS_OK.

A3. Rule §a: S(pqn) = 1.2404 / 1.2826 / 1.2706 (recomputed from the official export); seed 1 highest
    (asserted). submission/final.pt = runs/cand5m_pqn/ln_on/1/checkpoints/final.pt:
      5,683,645 bytes, sha256 f5ff00a56be7506dfaa5a9f99db7224446b3be4310eec9e47a8e97e5af0c9bc0 (force-added:
      *.pt is git-ignored). Under 50 MB -> committed.
    Interface check (folder laid out like the grader: starter files + our agent.py + pqn_net.py):
      import agent; seed_everything(0); load_policy('submission/final.pt') -> 8 actions, (True, 'all');
      act(uint8 zeros (4, 64, 84)) -> 6 (int); one 100-step episode on 1-1: 100 steps, return 1124.0,
      x_pos 1184, still 1-1. INTERFACE_CHECK_OK. No 2-1.

A4. PR #11; 10/10 test files on the merge result (tree cb716b2 == branch tree; main had not moved); merged
    -> 920b0df. Main checkout fast-forwarded (see risks). SUBMISSION FIXED AT 920b0df.
    GATE: passed -> Part B.

====================================================================================================
PART B — held-out evaluation (from main at 920b0df)
====================================================================================================
B1. Used as written: docs/preregistration.md §d / §j and scripts/eval_heldout.py.
    K = 10; episode 0 without no-ops; N_NOOPS = [0, 28, 19, 9, 22, 13, 16, 2, 11, 22] (script constant, checked);
    make_env(start='2-1', one_stage=True, shaped=False); random reference rng 2000+i; loader submission/agent.py.
    Conditions = the script's 12 (§d + §j) + random; ddqn_g099 is not among them.
      pqn, ddqn: every saved checkpoint (20 per seed); the last one has the same weights as final.pt
        (checked, all 6 runs: pqn step_05000192.pt, ddqn step_5000000.pt).
      pqn_noln, λ 0/0.35/0.5/0.9/1, E 2/4, ln_dense, ln_conv: final.pt only.
      150 checkpoints × 10 + 10 random = 1,510 episodes.
    Timing: one 1-1 episode (281 steps) 1.41 s alone (~200 steps/s) -> estimate < 1 h with 8 workers.

B2. Attempt 1 (22:58–00:49, ABORTED): 37 array tasks, 8 workers in parallel, default thread pools. CPU
    oversubscription: each worker ran ~15 threads, load average 63 on 8 CPUs, ~2 steps/s vs ~200 alone
    (98 s per 182-step episode). 6 tasks finished, ~12 h left. Stopped on Omar's decision; Omar decided, before
    anyone saw a held-out number, that attempt 2 is the official run. Files: results/heldout/attempt1_aborted/.
    Attempt 2 (00:50:23–01:02:01, OFFICIAL): same script, conditions, checkpoints, K, no-ops, 2-1 settings;
    OMP/MKL/OPENBLAS_NUM_THREADS=1 and torch.set_num_threads(1) in each worker (a wrapper that runs
    scripts/eval_heldout.py unchanged via runpy), at most 8 workers, each with its own out dir. 37/37 exit 0,
    no errors, no skips. Committed (56af0fd) before attempt 1 was opened.
    Reproducibility (after the commit): attempt 1's 6 finished tasks (pqn_noln, pqn_lambda0, seeds 0-2) vs
    attempt 2: 60/60 episodes identical (max_x, completed, steps, n_noops, checkpoint; wall_s excluded).
    Descriptive only; attempt 2 is official. results/heldout/repro_check_attempt1_vs_attempt2.txt.

B3. results/heldout/heldout_2-1.csv: 1,510 per-episode rows (ROW_FIELDS), task order.
    results/heldout/summary.csv: 151 rows, one per (condition, seed, checkpoint), never averaged over seeds,
    from the new scripts/summarize_heldout.py (reads only the per-episode file; tests/test_summarize_heldout.py
    -> SUMMARIZE_HELDOUT_TESTS_OK). eval_heldout.py's own --summarize averages over seeds, so it was not used.
    Final checkpoints (max_x mean [min, max] over 10 episodes; completion rate 0.000 in every row):
    | condition    | seed 0              | seed 1              | seed 2               |
    | pqn          | 499.8 [338, 736]    | 1007.8 [530, 1529]  | 1008.7 [461, 1529]   |
    | ddqn         | 586.0 [530, 642]    | 456.5 [454, 459]    | 435.0 [370, 463]     |
    | pqn_noln     | 672.4 [370, 1022]   | 342.5 [338, 343]    | 628.0 [530, 1202]    |
    | λ 0          | 462.0 [462, 462]    | 736.0 [736, 736]    | 876.8 [734, 1194]    |
    | λ 0.35       | 507.0 [87, 1529]    | 45.0 [45, 45]       | 550.7 [457, 1363]    |
    | λ 0.5        | 503.0 [443, 736]    | 40.0 [40, 40]       | 515.0 [451, 531]     |
    | λ 0.9        | 64.5 [63, 68]       | 566.5 [337, 1529]   | 807.2 [735, 1351]    |
    | λ 1          | 418.4 [320, 737]    | 530.0 [530, 530]    | 983.1 [331, 1549]    |
    | E 2          | 90.0 [90, 90]       | 370.0 [370, 370]    | 1072.6 [735, 1531]   |
    | E 4          | 1006.9 [457, 1527]  | 507.5 [451, 737]    | 728.6 [464, 1530]    |
    | ln_dense     | 455.4 [452, 457]    | 40.0 [40, 40]       | 1361.6 [1059, 1615]  |
    | ln_conv      | 332.2 [331, 337]    | 370.0 [370, 370]    | 1062.7 [736, 1612]   |
    | random       | 446.7 [320, 722] (one reference, no seed)                         |
    The submitted checkpoint (pqn seed 1): 1007.8. Reported only; never used to choose anything.

B4. starter/verify.py once, as the README says (`python verify.py submission/final.pt`), in a copy of starter/
    with our agent.py, pqn_net.py ("any model files it imports") and submission/final.pt (sha256 f5ff00a5…):
      STAGES CLEARED: 2
      GAME SCORE: 40050
    exit 0, 7.07 s. Full output (these 2 lines; nothing else printed) -> results/heldout/verify_output.txt.
    Reported only.

B5. PR #12; 11/11 test files on the merge result (tree 8ed36f6 == branch tree); merged -> 99b6e10; pushed;
    main checkout fast-forwarded.

====================================================================================================
PART C — merge round (no 2-1)
====================================================================================================
C1. PR #8 (ans/claims-answers, fc191cc): files docs/status/ans-changes.md, report/tables/claims.tex (Ans's);
    no PNG, nothing > 5 MB; 11/11 on the merge result (tree 89fb54d) -> merged 1df992c.
    PR #9 (ans/final-figures, dad7f5f): files ans-changes.md, palette.md, claims.tex, make_figures.py,
    palette.py, test_figures.py (Ans's); no PNG, nothing > 5 MB; palette.py == palette.md (10 colors, 5 line
    styles); "supplementary" restored: WarmGrey, dashed, marker 'x', regex in the test; Fig. 1a draws ddqn_g099
    and skips it with "data pending" while its data is missing (test). 11/11 on the merge result (tree 9267930).
    NOT merged: GitHub reports CONFLICTING/DIRTY (two merge bases, 4230158 and fc191cc, after #8); git merges it
    cleanly (ort and recursive, same tree 9267930). Pushing the local merge to main was refused by the harness,
    so I did not work around it. Commented on #9: Ans should merge origin/main into ans/final-figures and push.
C2. Abdou (origin/abdou/lambda-sweep, ffc526a): branch omar/replication-abdou from main; his 4 commits
    cherry-picked (authorship kept; add/add conflicts on official paths resolved to his version); one commit of
    mine moves his run outputs (results/data/var_lambda/lam{035,050,090,100}, runs/var_lambda/*/summary.json),
    lambda_sweep_{scores,verdicts}.csv, scripts/analyse_lambda_sweep.py, slurm/lambda_sweep.sbatch and the 2
    workstation scripts under results/replication/abdou/ (same subpaths) and drops his edits to export_data.py,
    conditions.md, PROJECT_LOG.md, results/data/, runs/. Diff vs main: 42 files, all under
    results/replication/abdou/, each blob identical to ffc526a. 11/11 on the merge result (tree 4db5963).
    PR #13 -> 74bd10a.
C3. Muhammet (origin/abdou/analysis, 0efdb4a): same procedure; his commits 560ede3 and 0efdb4a (5a5010f is a
    merge of main, nothing of his; skipped). Moved: run outputs + slurm/lambda_sweep.sbatch; dropped his
    export_data.py edit. Diff vs main: 37 files, all under results/replication/muhammet/, blobs identical to
    0efdb4a. 11/11 on the merge result (tree f402b13). PR #14 -> bd66e26.
C4. ddqn_g099 (56941287) at 01:15: tasks 0/1/2 RUNNING (6:52 / 6:49 / 6:41 elapsed), last logged env steps
    3,210,229 / 3,076,714 / 2,869,655, no final.pt yet. ~0.45M steps/h -> expected end ~05:00–06:30.
    COMPLETED checks (final.pt, 5,000,000 steps, no nonfinite) not possible yet.

Expected vs. observed:
  - §a gave seed 1 (S 1.2826), as expected.
  - §c: dense was predicted to deliver most of the gain (f >= 0.75); observed partial (f = 0.651). Conv
    predicted not to (f <= 0.25); observed f = 0.010.
  - Held-out: no checkpoint completes 2-1 in any of its 10 episodes (completion 0 everywhere); the random
    reference reaches max_x 446.7 on average. Reported only.

Surprises / risks:
  1. SUBMISSION PACKAGE: verify.py needs pqn_net.py next to agent.py (agent.py imports it; the README asks for
     "any model files it imports"). submission/ holds only agent.py and final.pt; submission/pqn_net.py is not
     in this step's allowed files, so it is not added. The verify and interface runs used a copy of
     src/pqn_net.py. Add it (or a copy) before handing in.
  2. My held-out estimate was wrong (oversubscription, attempt 1). Attempt 2 is official per Omar; attempt 1
     was not read until attempt 2 was committed; the two agree on all 60 shared episodes.
  3. eval_heldout.py records final.pt as 5,000,000 env steps (parse_env_steps); PQN finals are 5,000,192. Used
     as is; summary.csv carries the script's value.
  4. Preregistration §d/§e/§j name Muhammet as the runner and results/heldout/verify_submission.txt; per
     Omar's 12a rule change we ran it, and the file is verify_output.txt as the step asked.
  5. Beyond the literal file list: runs/var_lnplace/*/summary.json (6), committed as in 10b; results/heldout
     also holds attempt1_aborted/, attempt2_tasks/ (per-task logs) and the repro check.
  6. Main-checkout fast-forward after #11 was blocked by the 6 untracked runs/var_lnplace/*/summary.json
     (the live run folder). They were byte-identical to the merge's files; moved aside to job tmp, pulled,
     the checked-out files compared identical to the backups.
  7. PR #9 conflict on GitHub only (see C1).

Questions for Omar:
  1. Add submission/pqn_net.py (copy of src/pqn_net.py) so the submission folder is self-contained? (risk 1)
  2. PR #9: wait for Ans to merge main into his branch, or allow me to push a tested local merge to main?

Suggested next step: step 12b — after ddqn_g099 completes (~06:30): C4 checks, export ddqn_g099, criteria.csv;
  merge #9 once its head is updated.
Walkthrough: docs/walkthroughs/step12a.md

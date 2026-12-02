STATUS REPORT — step10d
Goal of this step:
  Re-sync from the repo after a lost session and audit the state (read-only): where we run, what is
  done/running, the λ-sweep job, every remote branch (commits, diffs, big files, collisions), Ans's change log.

What I built:
  PROJECT_LOG.md               one entry "step10d: re-sync audit" (summary line)
  docs/walkthroughs/step10d.md how the audit was done
  docs/status/step10d.md       this report
  Nothing else changed: no merge, no checkout, no push. git status before: only untracked runs/cand5m_ddqn,
  runs/var_epochs, runs/var_lambda (official Ibex runs, not yet committed).

How I verified it:
  hostname -> cn509-07-l; squeue -u $USER -> 56786990 bash R (3-day CPU allocation, ends 2026-12-03 21:55); cwd ok; CLAUDE.md present
  git rev-parse main origin/main -> both 5b2d4bc (the last step10c commit) => no direct push to main since 10c
  sacct -j 56893916 -X (λ sweep, Ibex, commit fc973ff):
    task  state      end (2026-12-02)  elapsed   exit
    0     COMPLETED  03:08:38          01:28:29  0:0
    1     COMPLETED  02:58:46          01:15:48  0:0
    2     COMPLETED  03:02:04          01:19:06  0:0
    3     COMPLETED  03:00:56          01:17:58  0:0
    4     COMPLETED  03:36:49          01:53:51  0:0
    5     COMPLETED  03:04:12          01:18:24  0:0
    6     COMPLETED  03:06:24          01:20:36  0:0
    7     COMPLETED  03:03:39          01:17:51  0:0
    8     COMPLETED  03:31:35          01:40:01  0:0
    9     COMPLETED  03:31:42          01:22:38  0:0
    10    COMPLETED  03:36:35          01:24:45  0:0
    11    COMPLETED  03:44:54          01:30:16  0:0
  git diff --stat 0caf77d -- starter/ -> empty

Results / measurements:
  Catch-up (from the repo):
    Done: ddqn (56840882), pqn and pqn_noln (56840622), pqn_lambda0 (56868178), Experiment C E=2/4 (56875247),
      Experiment B λ sweep (56893916). Pre-registration §a–§j frozen (step09/09b). Report skeleton (step10).
      Checkpoint ACL for Muhammet (step09c). Report fixes (step10c).
    Running: no GPU job. Only the CPU allocation.
    10b interim export: NOT DONE. No commit or log entry; results/data/ has no cand5m_ddqn, var_lambda or
      var_epochs. main's export_data.py EXPERIMENTS lacks var_lambda and var_epochs. Abdou's task file
      expected it Wed ~08:30; Ans's Q1 asks for it.
    useprefix=true (10c): DONE, 5b2d4bc (report/main.tex:74).
    Variation 2 (pqn_ln_dense/conv, "Omar step 11"): not run on Ibex.

  Branches (merge-base, commits since main):
    abdou/analysis      base 151e3d5; 1 commit, 560ede3 Muhammet Annayev 2026-12-02 00:38 "abdou-01c: Experiment B
                        lambda sweep sbatch (12 tasks, throttle 6)". Diff: slurm/lambda_sweep.sbatch only (+27).
                        No collisions, no big files. Superseded by our slurm/var_lambda_sweep.sbatch.
    abdou/lambda-sweep  base 151e3d5; 4 commits, Abdou Ben Romdhane:
                          31ce258 12-01 23:28 Prepare Abdou lambda sweep and log export
                          511b82f 12-01 23:54 Add direct GPU workstation lambda sweep launcher
                          e7fb52e 12-01 23:57 Automate lambda sweep analysis after workstation runs
                          ffc526a 12-02 10:14 Record Abdou KW lambda sweep results and verdicts
                        45 files, +794/-6. Largest file 619 KB; no .pt/.npz.
                        COLLISIONS: runs/var_lambda/lam{035,050,090,100}/{0,1,2}/summary.json (12; same paths as
                        the official Ibex runs, untracked here), results/data/var_lambda/** (24 .csv.gz),
                        results/analysis/lambda_sweep_{scores,verdicts}.csv, docs/conditions.md (M: rows say
                        "Abdou's clone ... done KW61144", main says job 56893916), scripts/export_data.py (M),
                        scripts/analyse_lambda_sweep.py, scripts/{run,finish}_lambda_workstation.sh (A).
                        Also PROJECT_LOG.md (M: a new section with λ results).
    ans/figures         base 5b2d4bc; a554db7 (11:08) ans-01 plan; 8d8fe36 (11:17) ans-02b update-count test.
                        5 files (docs, tests/test_update_count.py). No collisions. = PR #1.
    ans/figure-pipeline base 5b2d4bc; + 1e37c36 (11:29) figure pipeline, a76f783 (11:30) change log. 17 files.
                        Collisions: scripts/make_figures.py, scripts/palette.py (A, new). Largest 143 KB. = PR #2.
    ans/claims          base 5b2d4bc; + dcb2098 (11:51) claims table, fd1dba5 (12:11) questions. 20 files.
                        Collisions: same two scripts; also report/tables/claims.tex (M). = PR #3.
    selim/ln-placement  base 151e3d5; 7 commits, Salim Ksous, 12-02 01:11 -> 11:04 (a08b7f0 plan, bc1689e fixtures,
                        2077969 switch, 19525b4 tests, 1caa441 Linux verification, a9ccfa9 export, cac85ea comparison).
                        30 files, +829/-14. Largest 618 KB; no .pt/.npz.
                        COLLISIONS: src/pqn_net.py, src/pqn.py (cfg.placement, default None), scripts/train_pqn.py
                        (pqn_ln_dense/conv, VAR_LNPLACE_GRID), scripts/test_pqn.py, scripts/export_data.py,
                        runs/var_lnplace/ln_{dense,conv}/{0,1,2}/summary.json (6), results/data/var_lnplace/** (12),
                        results/analysis/ln_placement_{scores,verdicts}.csv.
    muhammet/*          no such branch. Muhammet's only commit is 560ede3 on abdou/analysis.
  Provenance of the branch runs (summary.json):
    Abdou λ sweep: host KW61144 (workstation, 64 CPUs, V100, no Slurm id), commit 31ce258 (branch-only), 5,000,192 steps,
      0 guard events, ~476-507 steps/s. Official Ibex λ sweep: gpu2xx nodes, Slurm ids, commit fc973ff, ~944 steps/s.
    Selim var_lnplace: host KW61145 (workstation, no Slurm id), commit 1caa441 (branch-only), 5,000,192 steps.
  λ-sweep results in branch files: YES, on abdou/lambda-sweep (PROJECT_LOG section, lambda_sweep_{scores,verdicts}.csv,
    24 logs). Muhammet: no results. ans/claims: make_figures.py reads var_lambda paths, and claims.tex cites the
    branch; no λ data committed there. ans-changes.md says a local preview with Abdou's branch matched his S values.

  ans-changes.md (origin/ans/claims, fd1dba5): printed in full in chat (132 lines; 14 questions; Q1-Q6 for Omar).

Expected vs. observed (verdicts):
  Expected each branch to touch only its owner's files. Observed: two branches contain their own training runs at
  official paths. One is an independent duplicate of an experiment we already ran on Ibex (λ sweep). The other is
  the Variation 2 runs that were planned for Ibex (step 11).

Surprises / risks:
  - TWO λ sweeps of the same 12 conditions exist: Ibex 56893916 (ours, §i fallback, "Abdou has no Ibex access") and
    Abdou's KW61144 run from his branch commit. Merging his branch puts KW summaries at the paths of the untracked
    official Ibex runs (git would refuse; forcing it would replace them) and writes results/data/var_lambda from KW.
    The group must decide which sweep is the reported one. Both cannot be reported under the same condition ids.
  - The audit displayed Abdou's λ S means and verdicts (his PROJECT_LOG section), and Selim's preview S values via
    ans-changes.md. I have not read any Ibex λ-sweep result. The criteria are frozen (§f), so this changes no rule.
  - Selim's runs used his unmerged code (1caa441) on a workstation. Main's pqn ran on Ibex at another commit. His
    change adds cfg.placement with default None; whether None keeps pqn's network bit-identical must be checked
    before merging (he added key fixtures for 'all'/'none').
  - abdou/lambda-sweep and selim/ln-placement both edit the same EXPERIMENTS line in scripts/export_data.py -> merge
    conflict. Both branch from 151e3d5 (older than main), so docs/conditions.md also conflicts with main.
  - 10b (interim export) is late. Teammates (Abdou, Ans) are blocked on it.
  - The CPU allocation 56786990 ends 2026-12-03 21:55; the handoff file is due before that.

Questions for Omar:
  1. Which λ sweep is the reported Experiment B: Ibex 56893916 (ours) or Abdou's KW61144? (The other could be a
     replication note, under a different id.)
  2. Are Selim's KW61145 var_lnplace runs accepted as the Variation 2 runs, or do we re-run on Ibex from merged
     main (step 11, ~1.7 h/task)?
  3. Do the 10b interim export now (cand5m_ddqn, var_lambda/lam0 + Ibex sweep, var_epochs), before any merge?

Suggested next step: Omar decides Q1-Q2; then do the 10b export from the Ibex runs, and merge the branches in order.
Walkthrough:             docs/walkthroughs/step10d.md

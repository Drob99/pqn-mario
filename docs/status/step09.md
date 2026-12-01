STATUS REPORT — step09
Goal of this step:
  Freeze conditions and all remaining rules (submission, variations 1-2, held-out protocol, verify.py)
  before any new result exists; file the group documents; fix run provenance; check teammate access
  and job status.

What I built:
  .gitignore + docs/report_plan.md + docs/group/{paper_choice_memo,pqn_explained}.pdf   (step09a, ab8b107)
    docs/tasks/*.md moved there and git-ignored; incoming/ removed
  docs/conditions.md          6 conditions: id, what, config, runs/ path, seeds, status, checkpoint steps
  docs/preregistration.md     no-held-out check; (a) submission rule -> seed 1; (b) lambda criterion (f3a7998);
                              (c) gap fraction f + 08a (a)/(b); (d) 2-1 protocol (K=10, n_i fixed); (e) verify.py once
  src/pqn.py, scripts/ddqn_ref.py   git_commit read at run START (2 lines each)
  docs/history_commit_map.txt provenance note: runs whose recorded hash != code that ran
  PROJECT_LOG.md, docs/walkthroughs/step09.md

How I verified it:
  sha256 of the 7 incoming files == after the move (ALL_UNCHANGED); git check-ignore -v docs/tasks/selim.md
    -> .gitignore:43:docs/tasks/
  No 2-1 numbers: grep of results/ runs/ share/ (json/md/txt/out/csv) for 2-1 evaluations -> none;
    episodes.csv rows outside world 1 -> none; guard_events 0 in all 38 summaries;
    eval_validation.json stages = 3-1, 1-1; verify.py outputs only on pretrained.pt and 4 smoke models (1-2 stages)
  final.pt vs step_05000192.pt (pqn seeds 0-2): all weights torch.equal; NOOP index 0 in stored actions
  n_i = default_rng(1000+i).integers(1,31), i=1..9 -> 28 19 9 22 13 16 2 11 22
  git_commit: called at END in both runners (before fix); START lines vs recorded -> 5 mismatched runs,
    training-code git diff empty for all but ddqn_ref/0 (log line only, identical for plain DDQN)
  python scripts/test_pqn.py -> PQN_TESTS_OK; test run recorded HEAD ab8b107 (start-time read works)
  step09 committed 18:08:59 with 56868178 still RUNNING (var_lambda unread); pushed, ls-remote -> 5c86ed9
  git diff --stat 0caf77d -- starter/  -> empty

Results / measurements:
  Submission rule (a): S(pqn) = 1.2404 / 1.2826 / 1.2706 -> seed 1 -> runs/cand5m_pqn/ln_on/1/checkpoints/final.pt
  Variation 2 thresholds: S̄_pqn 1.2646, S̄_noln 0.8620 -> f >= 0.75 iff S̄_arm >= 1.1639; f <= 0.25 iff S̄_arm <= 0.9627
  Jobs (18:05):  56840882 ddqn   seeds 0/1/2 at 2.89M / 2.73M / 2.73M after 6.1 h (~0.45-0.48M/h)
                                 -> ETA ~22:30 / ~23:10 / ~23:10 tonight
                 56868178 lambda0 seeds 0/1/2 at 2.72M / 3.32M / 2.79M after ~0.85 h
                                 -> ETA ~18:50 / ~18:30 / ~18:45
  One pqn 5M run (summary.json wall_clock_s): 1.35 / 1.39 / 1.61 h (ln_on), 1.32-1.64 h (ln_off); ~840-1050 steps/s
    -> variation 2 (3-6 tasks in parallel): ~1.6 h each once running, +queue time; sbatch 3 h is 1.9x
  Held-out checkpoints (§d): 132 files, ~750 MB (pqn 60 x 5.68 MB measured 341 MB; ddqn 60 projected 341 MB;
    12 finals ~68 MB)
  Teammate access (ls -ld chain): /ibex r-x, /ibex/user r-x, /ibex/user/abdaob0b drwx------ (BLOCKS),
    everything below is o+rX (dirs drwxr-xr-x, .pt -rw-r--r--). My only group is g-abdaob0b (personal).
    -> Muhammet and Abdou cannot read any checkpoint now. No permissions changed.
  Step 08d commits: b05eee5 (hash replacement + commit map), 3f7ed3c (ignore CLAUDE.md; log, walkthrough, status)

Expected vs. observed (verdicts):
  No held-out number existed before the freeze (as required).
  Provenance: expected the end-time read to matter for runs spanning commits; 5 past runs affected, code identical.

Surprises / risks:
  - The 56868178 and 56840882 summaries will record their end-time HEAD (new history); code is identical (noted).
  - pqn_stress summaries say "c35c3ff-dirty": tracked files were uncommitted when they ended.
  - Ibex docs (filesystem, FAQ, policy) say nothing about ACLs; the only documented shared space is a
    PI-approved /ibex/project/c####; the policy discourages sharing home directories (/ibex/user is not home).
  - Variation 2 paths runs/var_lnplace/ln_{dense,conv} are planned names; step 11 must use them.

Questions for Omar:
  1. Teammate read access to ~750 MB of checkpoints. Group read is impossible (no shared Unix group). Options,
     smallest first:
     A. (recommended) Per-user ACL, traverse only, on ONE directory:
          setfacl -m u:<muhammet_user>:x,u:<abdou_user>:x /ibex/user/abdaob0b
        Everything below is already world-readable, so this alone lets them read the checkpoints by path
        (they still cannot list /ibex/user/abdaob0b). getfacl works on this wekafs mount; setfacl is not
        mentioned in the Ibex docs, so I would test it and show getfacl. Needs their Ibex usernames.
     B. chmod o+x /ibex/user/abdaob0b: same effect for EVERY Ibex user (anyone knowing a path can read it).
     C. Copy the 132 files (~750 MB) to a location they can read: none exists without A/B or a PI-approved
        /ibex/project directory.
     Which one, and what are Muhammet's and Abdou's Ibex usernames?

Suggested next step: on your answer, set access (A) and post the paths; then Omar step 10 (report skeleton).
Walkthrough:             docs/walkthroughs/step09.md

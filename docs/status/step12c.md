STATUS REPORT — step12c
Goal of this step:
  ddqn_g099 in; DATA FREEZE (export, held-out once, criteria.csv, diagnostics, figures); then the first full report
  draft, every number traceable to a file at the freeze hash.

What I built:
  Data (PR #18, merged as 83384c9 = DATA FREEZE):
    results/data/ddqn_g099/{0,1,2}/episodes.csv.gz   export (export_data.export(), EXPERIMENTS set at runtime)
    runs/ddqn_g099/{0,1,2}/summary.json              like every other run (approved)
    results/heldout/heldout_2-1_ddqn_g099.csv        30 episodes, run once (prereg §k with §d/§j)
    results/heldout/summary.csv                      from both per-episode files; new last column role
    results/analysis/criteria.csv                    official, analyze_conditions.py
    results/analysis/diagnostics.csv, results/run_hardware.csv   + ddqn_g099 rows
    scripts/make_figures.py + tests/test_figures.py  Fig. 1b held-out panel (approved; outside the file list)
    report/figures/*.pdf                             regenerated
  Draft (this PR): report/main.tex, report/sections/*.tex, report/tables/*.tex, report/references.bib,
    report/draft/report_draft_v1.pdf, PROJECT_LOG.md, docs/walkthroughs/step12c.md, this file.

How I verified it:
  D0 sacct 56941287: 3/3 COMPLETED 0:0 (05:09 / 05:20 / 06:10).
  D1 per seed: final.pt present; total_env_steps 5,000,000; config gamma 0.99; guard_events 0; non-finite values in
     episodes.csv 0. Export round trip: zcat == runs/ CSV for all 3 seeds.
  D2 3 workers, 1 thread each, final.pt only, K = 10, n_noops 0/28/19/9/22/13/16/2/11/22; 30 rows; old per-episode
     file sha256 unchanged (80cf1f46...); summary.csv: first 151 rows identical except role=main.
  D3 criteria.csv = dry runs for every row (11i/12a); new suppl_ddqn_g099 only.
  D4 diff vs 12b CSVs: only added lines (15 + 3); batch sha256 2b03063bdd9c... unchanged.
  D5 figures: fig1_results.pdf 33,235 B; fig2_ablation.pdf 27,430 B; fig3_variations.pdf 43,401 B. Text via
     ghostscript txtwrite (pdftotext not installed): no "pending"; legends PQN (method) / DDQN (baseline) /
     DDQN, γ = 0.99 / random policy / PQN without LayerNorm / E = 2, 4 / λ sweep — no internal IDs, so no label fix.
     ddqn_g099 in Fig. 1a: yes (and in 1b as a point at 5M).
  D6 13/13 test files on the merge result (merge-tree == branch tree); PR #18 --match-head-commit -> 83384c9.
     DATA FREEZE AT 83384c96320398a0591bb2be61240094a8ecbee7.
  W7 latexmk (texlive 2022): 9 pages = 8 before the references + 1 of references. 0 overfull, 0 undefined.
  W8 lint (report/main.tex, sections/*, tables/*): 0 problems. Extra check on the compiled PDF text: 0 hits for
     pqn_/ddqn_/var_/cand5m/PROJECT_LOG/attempt/official/TODO/prereg/pending/§/.py/.csv.

Results / measurements:
  ddqn_g099: S 0.7866 / 0.7001 / 0.6967 (mean 0.7278) vs DDQN 0.8046, PQN 1.2646. 2-1 max_x 41 / 40 / 40 (random 446.7).
  Speed: PQN 963.4 vs DDQN 126.8 env steps/s -> 7.60x (6.62-8.28); recomputed from run_hardware.csv.
  Pages per section (start page; approximate share from the rendered pages vs. budget):
    title+abstract p1 ~0.45 (0.3; title block fixed by the template) | §1 p1 ~0.5 (0.9) | §2 p2 ~0.25 (0.4)
    §3 p2-3 ~0.9 with Table 1 (1.0) | §4 p2-4 ~1.4 with Fig. 1, Table 2 (1.2) | §5 p4-5 ~1.15 with Fig. 2, Table 3 (0.9)
    §6 p5-6 ~0.85 with Table 4 (1.0) | §7 p6-8 ~1.6 with Fig. 3 (1.5) | §8 p8 ~0.3 (0.3) | §9 p8 ~0.35 (0.4)
  Table 3 (claims) rows kept: speed, beats Double DQN, divergence without LN, λ = 0.65, final-layer LN.
    Dropped: gradient clipping (evidence only in PROJECT_LOG step07b, not in the freeze files) and reward clipping
    (the claim is in the authors' code, which the reference list cannot cite; reward scaling is explained in §3).

Expected vs. observed:
  §k prediction PQN S > ddqn_g099 S: held (1.26 vs 0.73). A larger γ made DDQN worse, not better.
  Fig. 1b: PQN above DDQN at most checkpoints, wide seed spread; no agent cleared 2-1.

Surprises / risks:
  - ddqn_g099 stands at x ≈ 40 on 2-1 for all 3 seeds and every start (2,005 steps, clock runs out), below random.
  - Seed 2 of ddqn_g099 recorded git_commit df0ce2f, seeds 0-1 b500e9a (no src/starter/training change between).
  - The main-checkout fast-forward first refused: the original runs/ddqn_g099/*/summary.json were untracked there.
    They were byte-identical to the committed copies; moved to a scratchpad backup, pulled, then compared again:
    identical.
  - export_data.py, eval_heldout.py and build_diagnostics.py do not list ddqn_g099; I extended their lists at
    runtime instead of editing scripts/ (commands in PROJECT_LOG). A clone cannot regenerate those rows with the
    scripts as they are.
  - report/refs.bib is no longer used (main.tex now reads references.bib); left in place, not deleted.
  - Zero page slack: §9 ends at the bottom of page 8.
  - The lint script is outside the repo (scratchpad), since scripts/ was not in this step's files.

GitHub sweep (before the freeze, at ~10:40):
  PRs #1-#17 all MERGED; none open. No branch with commits after 12b (04:03). Ahead of main: abdou/analysis (3, Dec 2
  13:10), abdou/lambda-sweep (4, Dec 2 10:14), selim/ln-placement (7, Dec 2 11:04): run outputs at official paths,
  already brought in by #6/#13/#14 under results/replication/ -> not merged. No issues. Nothing asked for a decision.
  No report/*.tex change by a teammate since 12b; Ans's claims.tex rows were kept and filled.

Questions for Omar:
  1. Lecture titles in references.bib (10, 11, 14, 15, 16-20) are my guesses from the prompt's topics; please check.
  2. Ans's full name: I used "Ans Rehman" (from the GitHub login); each member should check their line in §8.
  3. §1 states Theorem 1 and Theorem 2 in words; please check the wording against the paper.
  4. Delete report/refs.bib, and add ddqn_g099 to the three scripts' lists so a clone can regenerate everything?
  5. Table 2 gives both mean ± std (preregistration §d) and min-max (this step's rule); keep both?

Suggested next step: step 13 — number audit against the freeze files, owners revise their sections, page check.
Walkthrough: docs/walkthroughs/step12c.md

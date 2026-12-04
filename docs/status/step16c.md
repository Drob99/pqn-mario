STATUS REPORT — step16c
Goal of this step:
  Merge Muhammet's λ-schedule work without changing any existing condition, freeze the data again with the complete
  schedule runs, report them post hoc within 8 pages, and tag v1.1-submission (v1.0-submission unchanged).

What I built:
  src/pqn.py, scripts/train_pqn.py, scripts/test_pqn.py, scripts/export_data.py   merged from muhammet/changing-lambda
    (λ schedules; export_data also lists lambda_schedules)
  scripts/analyze_conditions.py     one post hoc comparison row (outside the listed files; needed so criteria.csv
                                    stays script-made)
  scripts/make_figures.py, scripts/palette.py, report/palette.md, docs/conditions.md   condition pqn_lambda_staged;
                                    Fig. 3a line (docs/conditions.md is needed by test_figures)
  results/data/lambda_schedules/, runs/lambda_schedules/   staged logs and summaries (moved from lambda_decay/57140615)
  results/exploratory/              Muhammet's four HTML plots
  results/analysis/criteria.csv (+1 row), diagnostics.csv (+12), results/run_hardware.csv (+3)
  report/sections/07a_lambda.tex, 07_variations.tex, 05_ablation.tex, 07b_lnplacement.tex, 09_limitations.tex,
    tables/criteria.tex, figures/fig3_variations.pdf, CS224_PQN_Mario_Report.pdf
  README.md, docs/checks/report_changes_16c.md, docs/walkthroughs/step16c.md, PROJECT_LOG.md

How I verified it:
  Inventory: git log main..origin/muhammet/changing-lambda; summary.json per seed; updates.csv non-finite scan;
    git merge-base --is-ancestor 27f9a68 main; squeue -u annayem; sacct for the staged jobs.
  Access: ls and getfacl on /ibex/user/annayem -> Permission denied, no ACL entry for abdaob0b -> fallback.
  Proofs (vs. a v1.0-submission worktree): (i) 64 lambda_returns cases torch.equal; (ii) pqn_mario, CPU, seed 7,
    3 updates: 18 weight tensors torch.equal, episodes.csv identical; (iii) tests 15/15, PQN_TESTS_OK,
    VEC_ENV_TESTS_OK; (iv) export_data.py: 0 modified files under results/data; (v) submission/ sha256 unchanged.
  Data: criteria.csv diff +1 line, 0 removed; diagnostics.csv +12, 0 removed; run_hardware.csv +3, 0 removed.
  Report: latexmk; lint 0 .tex, 0 build/PDF problems; audit 361 OK, 24 GIVEN, 0 FAIL; 0 undefined; 8.00 pages;
    no internal IDs in the PDF; AI-tell sweep of new text 0 hits.

Results / measurements:
  DATA FREEZE 2 AT 4c25b89c7c48d900d19d1ef460793ae94a597016 (PR #35).
  | schedule | seeds | S (last 500k) | vs λ = 0.65 (1.265) | status |
  | staged 1 -> 0.65 (300k) -> 0.65 (4M) -> 0 (4.5M) | 3/3 | 1.014 (0.988–1.035) | 0.65 better (3/3, a and b) | INCLUDED |
  | linear ramp to 0.65 by 1M | 1/3 running | - | - | NOT INCLUDED (running) |
  | cosine ramp to 0.65 by 1M | 0/3 done | - | - | NOT INCLUDED (running) |
  | normal around 0.65, σ 0.25 -> 0.02 | 0/3 done | - | - | NOT INCLUDED (running) |
  | linear / cosine decay to 0 by 4.5M | 0/3 | - | - | NOT INCLUDED (never submitted) |
  Final PDF: report/CS224_PQN_Mario_Report.pdf, 657,079 bytes, 8.00 body pages, 9 total,
    sha256 9201346ee717af014f530978332db8e774065279f5bb9d6634c24cde3bb1a0ce.

Expected vs. observed:
  Muhammet predicted the staged schedule would beat both fixed extremes (0.87 at λ = 0, 0.52 at λ = 1). It did
  (1.01), but it lost to fixed 0.65 by the rule, as his log also found.
  Expected the merge to change no existing condition: all five proofs hold.

Surprises / risks:
  - No read access to Muhammet's folders even after his setfacl: the top folder /ibex/user/annayem has no ACL entry
    for us. final.pt of the staged seeds is unverified, and diagnostics.csv has no checkpoint rows for them.
  - build_diagnostics.py on this CPU gives float32 last-digit differences (≤ 3e-7 relative) in 11 existing
    checkpoint rows; the frozen values were kept.
  - Staged runs used A100 GPUs (the main runs used V100); only throughput depends on this, and the report uses no
    staged throughput.
  - Fitting 8 pages needed seven small cuts, including two Sec. 9 topic sentences and candidate cut B4.

Questions for Omar:
  1. When the ramp runs finish, add them in a later step (new freeze) or leave them to the presentation?

Suggested next step: the presentation (step 16d), with the ramp schedules if they finish.
Walkthrough: docs/walkthroughs/step16c.md

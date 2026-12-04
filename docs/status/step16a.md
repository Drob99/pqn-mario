STATUS REPORT — step16a
Goal of this step:
  Merge draft v5 (caps, names), check the code for submission without changing its behavior, make the README the
  front door of the public repo, give the report a final text pass, and merge draft v6.

What I built:
  scripts/check_report_pr.py        WORD_CAPS 04 398, 05 276, 07b 350 (Omar's OK); PR #32 merged (v5)
  report/main.tex, sections/08      Abderrahmene Ben Romdhane
  submission/agent.py               docstring and comments only (history, step numbers, share/ path removed)
  submission/pqn_net.py             re-copied from src/pqn_net.py (docstrings changed there)
  src/, scripts/, tests/            comments and docstrings only, 47 files (+262/-421 lines with agent.py)
  README.md                         summary; run the submission; rebuild figures/tables; retrain; layout
  report/sections/01,03,04,05,06,09, tables/claims.tex, main.tex   term fixes, DDQN defined once
  report/draft/report_draft_v6.pdf  draft v6
  docs/checks/report_changes_16a.md, PROJECT_LOG.md, docs/walkthroughs/step16a.md

How I verified it:
  B1: git diff --stat 0caf77d -- starter/ -> empty.
  B2: every branch of agent.py's saved_architecture is used: 6 DDQN (no use_layernorm), 27 PQN (no placement),
    6 PQN (placement stored); no logic removed.
  B4: ast.dump with docstrings removed, before vs after: 53/53 files IDENTICAL (submission, src, scripts, tests).
    Q-values on the fixed 8-observation batch through submission/agent.py: torch.equal for all 39 finals
    (33 PQN, 3 DDQN, 3 DDQN gamma 0.99). cmp src/pqn_net.py submission/pqn_net.py: identical.
    Clean folder (starter .py + agent.py, pqn_net.py, final.pt; PYTHONPATH unset): 8 actions, act(zeros) = 6,
    100-step 1-1 episode ran (x = 1184). verify.py not rerun; README states its one run and output.
    Leftover scan (tokenize comments + ast docstrings) for step numbers, dates, names, PROJECT_LOG, TODO: 0 hits.
  T3: curl -sI https://github.com/Drob99/pqn-mario -> HTTP/2 200; clone with GIT_TERMINAL_PROMPT=0 and no
    credential helper -> success at 91e00b5; report link is exactly \url{https://github.com/Drob99/pqn-mario}.
  Report: grep sweeps for the C1 word list and the T2 substitutions; term counts across prose/captions/tables.
  Final: tests/ 15/15, test_pqn and test_vec_env OK; make_figures rebuilt byte-identical figures; latexmk;
    audit 348 OK, 22 GIVEN, 0 FAIL; lint 0 .tex, 0 build/PDF problems; 0 undefined; 7.93 pages.

Results / measurements:
  v5 merged: PR #32 (91e00b5), tests 15/15 on the merge result.
  Draft v6: 7.93 pages before the references (9 PDF pages).
  PDF: https://github.com/Drob99/pqn-mario/blob/main/report/draft/report_draft_v6.pdf
  Report changes: C1 0 hits; T2 4 fixes (Sec. 3, 4 x2, 5); C2 DDQN defined in Sec. 1 (and the abstract), 4
    later "Double DQN" -> "DDQN"; C3 rubric: every bullet met (quotes in docs/checks/report_changes_16a.md).
  The one run-time-visible code change: --help text of eval_heldout.py, summarize_heldout.py, train_pqn.py
    (they print __doc__).

Expected vs. observed:
  Expected agent.py to have removable code: none; all three architecture branches serve real checkpoints.
  Expected comment-only edits to leave every AST and Q-value unchanged: they did (53/53, 39/39).
  Expected some AI-tell words in the prose: none were found.

Surprises / risks:
  - History remains in code strings, which B4 forbids changing: output titles with step tags (analyse_overnight,
    analyse_preflight, bench_explore_go, cost_model), the criteria.csv labels "PROJECT_LOG 07c (bd48de8)", member
    names in check_report_pr.py's owner map, and hard-coded /ibex/user/abdaob0b/... runs paths in
    eval_heldout.py, build_diagnostics.py and two tests.
  - The vec_env.py module docstring is much shorter; the two correctness points stay in the function docstrings.
  - The 7.1 variation's "we observed" refers to the paper's Atari-10 result, not our runs (form met; noted in C3).

Questions for Omar:
  1. Change any of the code strings above (output titles, criteria.csv labels, Ibex paths)? Changing them changes
     outputs or committed files, so this step left them.

Suggested next step: members read report_changes_16a.md and v6; then the final submission check.
Walkthrough: docs/walkthroughs/step16a.md

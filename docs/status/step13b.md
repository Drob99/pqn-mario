STATUS REPORT — step13b
Goal of this step:
  Merge Abdou's PR on his own work, apply every theory fix (all sections, Omar approved), check the 21 GIVEN numbers,
  make the held-out summary reproducible without Ibex, check the repo for public release, and freeze draft v4.

What I built:
  report/sections/07a_lambda.tex     (#28, on Abdou's merged #25) first sentence in the handout form
  report/sections/01_summary.tex     deadly triad as run; Peng's Q(lambda) / Kozuno et al.; "narrow" removed
  report/sections/03_implementation.tex  5,000,192 vs 5,000,000 environment steps (audited)
  report/sections/04_results.tex     held-out run once, deterministic; rule-fixed submission; trimmed to 393 words
  report/sections/06_claims.tex, report/tables/claims.tex, 07a_lambda.tex   wording nits
  scripts/summarize_heldout.py       defaults to both per-episode files; role column; summary.json from repo runs/
  tests/test_summarize_heldout.py    + repo-path fallback test, + plain command == committed summary.csv
  README.md                          plain summarize command; submission + verify.py steps
  docs/checks/given_numbers.md, public_readiness.md, report_changes_13b.md (old -> new per section and owner)
  docs/checks/theory_compliance.md, handout_compliance.md (13b resolution sections)
  report/draft/report_draft_v4.pdf, PROJECT_LOG.md, docs/walkthroughs/step13b.md

How I verified it:
  Abdou's push: 172c5a7 (Abdou Ben Romdhane, 22:18:27, "Restore source comment on lambda citation"), on
    abdou/report-revision (#25), only 07a_lambda.tex l.5; branch vs main touches only 05_ablation, 07a_lambda.
    check_report_pr 25 on the new head: (a)-(e) PASS. #28 = merge of his branch + our sentence: as Abdou (a)-(e)
    PASS, 07a 200/207, 7.84 p; tests 15/15 on the merge result; merged --match-head-commit; #25 shows MERGED.
  Theory fixes: audit 348 OK, 21 GIVEN, 0 FAIL; lint 0; caps: 04 393/393, 06 316/316, 07a 203/207.
  Kozuno wording: arXiv 2103.00107 abstract fetched: "provided that the behavior policy slowly tracks a greedy
    policy"; it does not mention importance sampling ("non-conservative": does not cut traces).
  GIVEN: PQN.pdf text (Table 5 PDF p. 42, abstract p. 1, Sec. 5.5 p. 11); authors' pqn_atari.yaml l.22 (fetched);
    starter/train.py l.45; sha256 submission/final.pt == runs/cand5m_pqn/ln_on/1/checkpoints/final.pt; x<=50 data.
  summarize_heldout: test 6/6; plain command -> no git diff. Fresh clone of omar/step13b under strace: export,
    analyze_conditions, summarize_heldout, make_figures -> 0 files opened under the Ibex checkout (venv excluded);
    criteria.csv, summary.csv byte-identical; figures identical except CreationDate; audit/lint/build as in main.
  Submission: copy of starter/ + agent.py + pqn_net.py -> agent.load_policy(final.pt), act() on zeros -> 6 (8 actions).
    verify.py itself not run (it plays into 2-1).
  Public: git log --all -p (2.9 MB text) regex scans; git log --all -- CLAUDE.md docs/tasks -> 0 commits.
  Final: latexmk OK; 15/15 test files pass.

Results / measurements:
  Draft v4: 7.99 pages before the references (9 PDF pages); audit 348 OK / 21 GIVEN / 0 FAIL; lint 0/0.
  PDF: https://github.com/Drob99/pqn-mario/blob/main/report/draft/report_draft_v4.pdf
  GIVEN: 21/21 VERIFIED (4 with a nuance: envpool reward_clip may be sign(r); no number affected).
  Public readiness: no secrets / keys / IDs / phones; CLAUDE.md and docs/tasks never committed; no paper PDFs.

Expected vs. observed:
  Expected Abdou's push to need both fixes: he fixed the % src himself; only the handout form was ours.
  Expected the theory fixes to fit the caps: Sec. 4 went 19 words over and was trimmed in its own text.
  Expected figures byte-identical on a fresh clone: identical except the matplotlib CreationDate.

Surprises / risks:
  - 7.99 pages: any added line on Friday pushes the body past 8 pages. Cuts must come with any addition.
  - Omar's suggested 7a wording ("one of its most important choices") overstates the paper ("an important design
    choice"); used the citation without that clause.
  - Kozuno's abstract supports the convergence condition, not the words "importance sampling" (that rests on Eq. 2).
  - Figures carry a CreationDate; byte-identity needs savefig(metadata={'CreationDate': None}) in make_figures.py
    (not in this step's files).

Questions for Omar:
  1. Public release: accept the personal email on 1 commit (known since 08d), or rewrite history before going
     public? And the Ibex username in 113 files (checkpoint paths): fine as is?
  2. make_figures.py CreationDate fix: do it in step 14?
  3. Members should review docs/checks/report_changes_13b.md on Friday (Sec. 4 was trimmed by 19 words).

Suggested next step: step 14, fresh-clone reproducibility on a non-Ibex machine (and the CreationDate fix if approved).
Walkthrough: docs/walkthroughs/step13b.md
Commit:                  e99881c

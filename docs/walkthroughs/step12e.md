# step12e — tooling for tonight's merges and Friday's audit

## The big picture

The data are frozen (83384c9) and the draft is complete. From tonight, each member revises their own section in a PR.
Two things can go wrong silently: a number drifts away from the frozen value (a typo, or a sentence rewritten around
an old number), and a PR grows past the page limit or touches someone else's section. This step adds one command
for each risk:

- `scripts/audit_numbers.py` — every number in the report, checked against the file its `% src:` comment cites.
- `scripts/check_report_pr.py <PR>` — five PASS/FAIL checks on the result of merging a PR, before anyone merges it.

No prose changed, and the compiled PDF's text is byte-identical to draft v2. Only `% src:` comments were rewritten,
because the old ones were free text that a script cannot follow ("DDQN episodes.csv.gz (0.8046)").

## The `% src:` format (in the docstring of audit_numbers.py)

One line of the report is one sentence (or one table row), and its comment lists ITEMs separated by `;`:

| ITEM | example | supplies |
|---|---|---|
| csv / json reference | `results/analysis/criteria.csv comparison=ablation_ln_S S_arm_mean S_arm_min` | the cells of the rows that pass the filters; with several rows (seeds), also mean, min, max, std (ddof = 1), sum, count |
| window filter | `results/data/cand5m_ddqn/0/episodes.csv.gz env_steps>max-500000 stages_cleared` | rows in the last 500k steps; the mean is that seed's S |
| regex on a text file | `results/heldout/verify_output.txt /GAME SCORE: (\d+)/` | the numbers in the groups |
| expression | `= mean[results/run_hardware.csv condition=pqn env_steps_per_s] / mean[... condition=ddqn ...]` | one computed value (the 7.60 speed ratio) |
| given | `given 128 (paper App. E, Table 5)` | a value no script can read (the paper, a design choice); listed as GIVEN for a person to check |
| anything else | `docs/preregistration.md (f)` | a note; printed, supplies nothing |

A number passes if it agrees with any supplied value **after the rounding the text uses**: "1.26" means the value is
within 0.005 of 1.26; "5M" within 0.5M of 5,000,000; "65\%" compares 65 with 100 × 0.650991. That is the definition
of "the text rounds the value correctly", and it is all the audit can check.

## scripts/audit_numbers.py, in reading order

- **EXEMPT**: the numbers the audit skips, each a regex with a reason: stage names (2-1), `\cref`/`\cite` and their
  notes, paper locators (Sec. 5.5, Thm. 2, Fig. 5a, Variation 3), LaTeX lengths, notation subscripts (ℓ₂, r_t),
  "3 seeds" and the "last 500k" metric window, and the claims table's row numbers. The list is printed on every run.
- **Files**: reads a file at a git revision (`git show REV:path`, default HEAD) or from the working tree
  (`--worktree`). Reading at a revision is what "at the current commit" means, and it lets check_report_pr audit a
  merge result that is not checked out anywhere. Globs (`runs/var_lambda/*/0/summary.json`) are matched against
  `git ls-tree`; a `*` never crosses a `/`, as in a shell.
- **numbers_in**: removes the exempt parts, then finds numbers. Inside `$...$`, `1/15` is one number (the reward
  scale); outside, `0/30` is two (0 cleared of 30). It understands `1{,}405`, `5M`, `300k`, `65\%` and
  `2.5 \times 10^{-4}`, and turns `--` (a range) into "to" so that 0.70--0.79 is not read as 0.70 and −0.79.
- **agrees / closeness**: the rounding rule above. When several values agree, the closest is shown (so "0" in
  "λ = 0" is attributed to λ = 0, not to a difference of −0.397), with data before GIVEN on a tie.
- **with_aggregates**: several rows give their mean, min, max, std, sum and count. A long selection (more than 10
  rows, such as a run's 1,000 episodes) supplies only these aggregates: no sentence quotes a single episode, and the
  raw rows would let any small whole number pass.
- **table_values / json_values / regex_values / expr_value**: one reader per ITEM kind. `expr_value` evaluates only
  `+ - * /` on numbers and `AGG[ITEM]` terms, through Python's `ast` with a whitelist (no `eval`).
- **item_values**: decides the kind of an ITEM. A cited file or column that does not exist is a FAIL ("cannot
  resolve"), not a silent note.
- **report_lines / audit / main**: every non-comment line of main.tex (after `\begin{document}`), sections/ and
  tables/, except display equations. Output: one row per number (file, line, number, value, status, source), the
  notes, and `AUDIT: n OK, n GIVEN, n FAIL`; exit 1 on any FAIL.

**Limits.** The audit checks the number against the value; it cannot check that the comment cites the *right* value.
A whole number ("1", "3") agrees with many values, so for those the source column is the closest match, which a
reader should glance at (for example, "± 1" in Table 1 is shown as config.gamma = 0.99, while its real source is
the std of 0.58 on the same line). The 21 GIVEN rows (paper values, design constants, the reward-clipping interval)
are checked by hand.

## scripts/check_report_pr.py, in reading order

- **OWNERS, WORD_CAPS, NAME_KEYS**: the step prompt's tables. Omar owns every file not listed for someone else. The
  caps are the 12d word counts, so a section may change words but not grow.
- **login_to_name / member_of**: GitHub login → commit author name, from the repository's commit history on GitHub
  (`gh api .../commits`), then → member by first-name keys (Selim/Salim both map to Selim). Printed on every PR run.
- **run_checks**: `git merge-tree --write-tree main head` gives the tree main would have after the merge, without
  touching any checkout. Then:
  (a) `git diff --name-only main tree` must list only the author's files;
  (b) audit_numbers on that tree passes, and for each changed .tex file the multiset of number texts on main minus
      the one in the tree is empty ("1.26" may not disappear, even if the audit would pass without it);
  (c) prose words (lint_report.prose_words) of each changed capped section ≤ its cap;
  (d) the tree's report/ is extracted to a temporary folder and built with latexmk; lint_report must report nothing;
  (e) the \posmark page table must put the end of the body at ≤ 8 pages.
- **main**: a PR number (author from GitHub), or `--head BRANCH --author NAME` for a local branch; `--no-build`
  skips (d)'s build part and (e).

## Tests

- `tests/test_audit_numbers.py`: number formats and exemptions; on a tiny temporary report, a correct number passes,
  a wrong one (0.85 for 0.8046) fails, one without a source fails, a ratio expression passes, an exempt-only line is
  skipped.
- `tests/test_check_report_pr.py`: fake commits on top of HEAD made with git plumbing (temporary index,
  `hash-object`, `commit-tree`; no branch, no checkout change). One word changed by its owner passes all checks;
  the same change by another member fails (a); a changed number fails (b); 30 added words fail (c).

## Hygiene

- `slurm/eval_heldout.sbatch`: `--array=0-39` (13 conditions × 3 seeds + random = 40 tasks), with a comment that the
  held-out evaluation is frozen and must not be rerun.
- `scripts/build_diagnostics.py`: the docstring lists ddqn_g099 among the final_ckpt conditions.

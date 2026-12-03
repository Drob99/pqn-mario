# Step 13a walkthrough: merge the members' revisions, check the report against the handout and the theory, draft v3

## Big picture

The report is written. Each member revised their own sections in a PR. This step merges those PRs safely and
checks the merged report against two standards:
- the handout's rules (does the report have what the graders look for?);
- the theory (does any sentence claim more than its source?).

It then freezes the result as draft v3.

Almost no code changed:
- one test was fixed;
- the citation keys in two .tex files changed;
- the bibliography, the README and the docs changed.

The work was checking, and the walkthrough follows the order in which it was done.

## 0. Allocation and origin

`scontrol show job $SLURM_JOB_ID` gave 57046920 on cn504-15, ending 2026-12-05 21:49.

After `git fetch`, every local branch was compared with origin:
```sh
git rev-list --count <branch> --not --remotes=origin
```
This counts commits that no remote branch contains. Only `scratch-pr3-merge` has one: an old local test
merge. Nothing pushed before the old allocation ended was lost.

## 1. Was step 12e finished?

Yes. The status file, both scripts, both tests, the array range 0-39 and the docstring are on main. All
15 test files pass, and `audit_numbers.py` prints 0 FAIL.

## 2. Merging the member PRs

The rule: a PR is merged only if `scripts/check_report_pr.py N` prints SAFE TO MERGE and all tests pass
on the merge result. The merge result is main plus the PR, which is what main will contain, not the PR
head.

The tests ran in a throw-away worktree:
1. check out `origin/main`;
2. `git merge --no-ff origin/<branch>`;
3. run every `tests/test_*.py`;
4. remove the worktree.

Each merge used `gh pr merge N --merge --match-head-commit <sha>`, so GitHub refuses the merge if the
author pushed after the check. After each merge:
- the main checkout was fast-forwarded;
- the checker was rerun on the remaining PRs, because each merge changes the base they are checked
  against. The page count, for example, went from 7.77 to 7.86 with #23.

**The first test failure was the test's fault, not the PR's.**
- `tests/test_check_report_pr.py` builds fake PRs by replacing the fixed phrase "Both agents trained from
  scratch" in `04_results.tex`.
- Muhammet's PR #24 rewords that sentence, so on its merge result the phrase no longer exists and the
  test's `assert text.count(old) == 1` fails.
- The fix (PR #26, merged first) is a small function, `unique_word()`. It takes the prose of
  `04_results.tex` at HEAD (comment lines and LaTeX commands removed) and returns the first lowercase word
  of 6 or more letters that occurs exactly once in the file. The fake edits change that word, so the test
  no longer depends on what the members write.
- The number test now replaces `$S = 1.26$` alone, without the verb before it ("reached" became
  "averaged" in #24).

**Order and outcome:**
- #24 (Muhammet): merged.
- #21 (Ans): merged. The comment conflicts that step 12e predicted had already been resolved on Ans's
  branch: GitHub merged it cleanly and the number check passed.
- #23 (Selim): merged.
- #25 (Abdou): one FAIL.
  - Abdou split a sentence in two, so line 5 of `07a_lambda.tex` now contains `Ch.~12` (digits) without a
    `% src` comment. The lint rule is: every line with digits names its source.
  - The exact fix, appending `% src: Sutton and Barto (2018), Ch. 12` to that line, was applied to a local
    copy of his branch. The checker then printed SAFE TO MERGE, and that fix was posted as a PR comment.
  - Not merged.

## 3. Lecture citations

The lecture keys were `lec10` … `lec20`, and Sec. 7c cited `lec16`–`lec20` for PPO. Omar checked the
lecture PDFs and gave this mapping:

| Topic | Lecture |
|---|---|
| Q-learning | 10 |
| Deadly triad | 11 |
| DQN, target network, replay buffer | 14 |
| Double DQN | 14 (15 may be added) |
| PPO and its multiple epochs | 19 |

So:
- the DQN sentence cites `lec14`;
- the Double DQN sentence cites `lec14,lec15`;
- PPO cites `lec19` only.

The bib notes now give the course title: "Lecture notes, CS224 Introduction to Reinforcement Learning,
KAUST, Fall 2026". The entries for lectures 16, 17, 18 and 20 are no longer cited and were removed. The
report never mentions GAE, so Lecture 20 is not needed. λ-returns stay cited to Sutton and Barto, Ch. 12.

To show that no prose changed, both PDFs were converted to text (`gs -sDEVICE=txtwrite`) and diffed word
by word: the PDF of main and the PDF of this branch. Only these changed:
- citation labels ("Orabona, 2026c; Orabona, 2026d" and so on);
- the reference entries.

The other differences come from words joined at different line breaks.

## 4. Compliance checks

**`docs/checks/handout_compliance.md`** has one row per handout rule, saying where the report meets it.
Two findings needed action:
- **The repository is private** (`gh repo view --json visibility` → PRIVATE). The TA must be given access
  before submission. This is the only FAIL.
- **The README** covered only the step-08 runs. It now has:
  - the commands that rebuild every figure and table, and which script and file make each one;
  - all seven training sbatch files;
  - the `submission/pqn_net.py` path.

The README commands were not just written down but run on a fresh clone. They regenerate
`criteria.csv` and `run_hardware.csv` identically, and the three figures render pixel-identically; only
the PDF creation date differs. That run also found a trap:
- `scripts/summarize_heldout.py` with its defaults reads only the first held-out file.
- The committed `summary.csv` was made in step 12c by calling `summarize()` on both files and adding a
  `role` column.
- The README now gives that exact call, which rebuilds the committed file byte for byte. It warns against
  the default.

**`docs/checks/theory_compliance.md`** lists every theoretical statement with its source and a verdict.
The six statements the step asked about:

| # | Statement | Verdict |
|---|---|---|
| 1 | Deadly triad as run | **Missing.** Sec. 1 calls the data "close to on-policy" and never says that PQN, with ε-greedy behavior, a greedy max target and 8-epoch reuse, still has all three parts |
| 2 | Peng's Q(λ) uses no importance sampling | Not stated; the citation is right |
| 3 | Theorem assumptions not met, so the claims are empirical | Correct |
| 4 | Reward scaling keeps the greedy policy | Correct: for c > 0, every Q-value scales by c, so the argmax is the same |
| 5 | 5,000,192 vs. 5,000,000 steps | **Missing.** 9,766 rollouts × 512 = 5,000,192 |
| 6 | Held-out protocol | Partly stated. "The repeated evaluation matched all 60 shared episodes" is unexplained and reads as if 2-1 was run twice. Fact: an aborted first attempt, not read until the official run was committed |

Every fix is a prose change in a section owned by Omar or by a member, so the file proposes the wording
and changes nothing.

## 5. Draft v3

- `latexmk` builds the report.
- `audit_numbers.py`: 342 OK, 21 GIVEN, 0 FAIL.
- `lint_report.py`: 0 problems, 7.84 pages before the references.
- The PDF is saved as `report/draft/report_draft_v3.pdf`.

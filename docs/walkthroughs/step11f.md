# Step 11f: backfilled status, a replication PR, and merge round 2

## Big picture

- The 11e report is now saved, as CLAUDE.md requires.
- Selim's replication runs (PR #6) entered `main` under `results/replication/selim/`, clearly apart from
  the official runs.
- Ans's revised figure pipeline (#2) was merged.
- Two PRs wait for their owners (#3, #4).
- The step also found a failing test on `main`, and the reason I missed it.

## PR #6: proving a replication is what it says

A replication is useful only if it is (1) the files Selim produced, unchanged, and (2) a separate run from the
official one. Both are checked by content hash (sha256):
- **Same as before.** Each moved file is compared with the same file at its old path on `selim/ln-placement`.
  All 20 are identical, so the move changed nothing.
- **Not ours.** Each CSV is decompressed and its hash compared with the official CSV in
  `runs/var_lnplace/`. All 18 differ.

The summaries also show a different machine (KW61145, no Slurm job) and Selim's branch commit. S is recomputed
with the same `facts()` function every pre-registered verdict uses, so the replication numbers are
comparable with the official ones when those are computed.

## Retargeting stacked PRs

Ans's PRs were stacked: #2 targeted `ans/figures` (#1's branch), and #3 targeted #2's branch. After #1 merged,
merging #2 into `ans/figures` would not reach `main`. `gh pr edit N --base main` changes the target, and the PR
then shows only its own changes against `main`.

## Why GitHub said #3 conflicts when git said it doesn't

`ans/claims` merged `main` at one point *and* contains #2. Seen from `main`, it therefore has two "last common
ancestors" (a criss-cross).
- Git's default merge (`ort`) builds a virtual ancestor and merges cleanly (`git merge-tree` exits 0).
- GitHub's check reports a conflict: the PDF files were added with different content on the two paths.
- Rather than force a merge GitHub refuses, Ans is asked to merge `main` into his branch once. That leaves a
  single common ancestor, so GitHub agrees.

## The failing test, and the process fix

`tests/test_figures.py` checks that every condition id in `docs/conditions.md` has a figure style. That's a
good test, and it caught a real gap: `ddqn_g099` (step 11c) has no style. It passed on Ans's branch only
because his copy of `docs/conditions.md` predates `ddqn_g099`.
- **Lesson:** test the **merge result**, not the PR head. `git merge-tree --write-tree main <pr>` gives the
  merged tree without touching any branch, and a worktree of it can run the tests.
- From the next round on, that is the check before every merge.

# Step 11g: merge round 3 (merge result tested first)

## Big picture

- Muhammet's held-out evaluation harness (PR #4) entered `main` as 4b8541f. It is the code that will
  evaluate every condition on stage 2-1 after training, so it had to be safe to test without breaking
  the blind rule.
- Ans's claims table (PR #3) is held for one reason: the test that every condition has a figure style
  still fails, because `ddqn_g099` has no style. Omar's style decision is now on the PR.
- No Abdou PR and no Muhammet replication PR this round.
- Two read-only checks: (1) the code that produced Selim's replication runs is the same as the code
  behind the official runs; (2) the `ddqn_g099` job's progress and finish time.

## The standing rule: test the merge result, not the PR head

A PR branch can pass its tests while `main` plus the PR fails, because `main` moved on (11f lesson).
So before each merge:
1. `git merge-tree --write-tree origin/main origin/<branch>` computes the merged tree without
   touching any branch. Exit code 0 means no conflict.
2. A detached worktree of that tree runs every test file: `scripts/test_pqn.py`,
   `scripts/test_vec_env.py` and all `tests/test_*.py` (nine files after #4).
   - The worktree has to be a real git checkout (`git worktree add --detach`), not a `git archive`
     copy. `test_pqn.py` records the git commit and calls `git status`, which fails without `.git`.
   - For #4, `git commit-tree` made a throwaway commit of the merged tree so it could be checked out.
3. After the merge, `main`'s tree hash is compared with the tested tree. They are equal
   (d2b6f5c…), so the tests ran on exactly what `main` now holds.

## PR #3: why "mergeable" is not enough

Ans did what 11f asked: he merged `main` into `ans/claims` (621c90f). That leaves one common ancestor, so
GitHub now shows MERGEABLE/CLEAN, and the merged tree equals his head tree. All 7 changed files are in his
owner list. The palette file still matches `report/palette.md` (9 colors, 4 line styles).

`tests/test_figures.py` still fails on the merge result: `ddqn_g099` is listed in `docs/conditions.md`
but has no entry in `STYLE` or `PATHS`. Merging would keep `main` red, and this PR is the natural place
for the fix, so it waits.

The PR comment gives Omar's rule: same method = same color, the variant gets the line style. So
`ddqn_g099` gets WarmGrey, a dashed line and an open marker. It also points out a trap in the test:
`test_palette_matches_report` takes a condition's line style from the first word of the palette.md "use"
column. If `ddqn_g099` were written next to `ddqn` under "baseline", the test would demand dotted and
fail. A separate role (e.g. "supplementary dashed") avoids that and keeps the check active. Dashed is
already used by the ablation `pqn_noln`, a PQN condition with a different color, so it does not clash
with any DDQN-family condition.

## PR #4: what "construction-only" means for 2-1

The blind rule: no network runs on 2-1 before the final evaluation. The new test only builds the env and
checks the spaces:
- `make_env(start='2-1')`, then `Discrete(n = len(COURSE_MOVEMENT))`, `Box` of shape (4, 64, 84) and
  dtype uint8, then `close()`.
- No `env.reset()`, no `env.step()`, no policy. The only `reset()` elsewhere in the file is the no-op
  policy wrapper's, on a zero array.

To be exact: the emulator wrapper's constructor (`nes_py/fastmario.py`, `CourseMarioBase.__init__`)
calls `self.reset()` and skips the start screen itself. Any 2-1 env does this when it is built. No agent
action is taken, so the test counts as construction-only. The test uses default `make_env` arguments, not
the evaluation's `one_stage=True, shaped=False`. The spaces are the same either way.

## Provenance of the replication code

Selim's replication recorded commit 1caa441; the official var_lnplace runs recorded 9709a48. The question
is whether anything the training reads differs between them.
- `git diff --stat 1caa441 9709a48 -- src/ scripts/train_pqn.py` is empty. The grids live inside
  `train_pqn.py`; there is no separate config file.
- `starter/`, `scripts/env.sh` and `requirements.lock.txt` are unchanged too. The commits in between add
  docs, exported data, run summaries, `export_data.py` and two sbatch launchers.
- The recorded `config` dicts (23 fields, including `placement`) are identical for all 6 run pairs.

So the two sets of runs differ only in the machine (KW61145 vs Ibex GPUs), and therefore in
non-deterministic numerics. Code and settings are the same.

## ddqn_g099 progress

The rate comes from the last two 250,000-step checkpoint timestamps; it agrees with the average since
start within 1.3%. ETA = remaining steps / rate. All three tasks finish around 05:00–06:10 on Dec 3, far
inside the 24 h limit.

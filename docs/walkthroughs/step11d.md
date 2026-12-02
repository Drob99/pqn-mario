# Step 11d: merge round 1

## Big picture

Teammates work on branches and open pull requests (PRs). Omar is the only person who merges into `main`.
A merge round checks each PR against three things before it reaches `main`:
1. **Ownership.** Every changed path must be in the owner's list in `docs/tasks/<name>.md`. Official paths
   (`src/`, `runs/`, `results/data/`, `docs/conditions.md`, `docs/preregistration.md`,
   `scripts/export_data.py`) change only through Omar's own steps.
2. **Tests.** The PR's own tests must pass on a *clean* checkout of the PR, not in our working tree, which
   holds untracked runs and could hide a missing file.
3. **Rules.** The protocol rules: the blind 2-1 rule, the pre-registration and the report palette.

## How each check was done

- **Facts per PR.**
  - `gh pr list` / `gh pr view` give the base, head and author.
  - `git diff --name-status main...<head>` lists only the PR's own changes: the three dots diff against the
    merge-base, so commits merged in from main don't count.
  - `git cat-file -s <head>:<path>` gives each file's size without checking it out.
- **Clean checkouts.** `git worktree add --detach <dir> origin/<branch>` puts a second, independent
  checkout of a branch in the scratchpad. Each PR's tests ran there with `PYTHONPATH=<worktree>/starter:<worktree>`
  and our venv. The worktrees were removed afterwards.
- **PR #4 (held-out harness).**
  - Read against §d: no no-ops in episode 0, the fixed n_i list, the stage and env flags, the random
    reference seeds and the CSV columns.
  - Its test file also steps an untrained network on 2-1. That isn't a result, but it would run on every
    full test pass on main. Omar decided it must go, so that test was not run, and the PR stays open with
    a comment.
- **PR #5 (activation norms).**
  - Forward hooks only *read* each conv/dense output; its test checks the Q-values are `torch.equal` with
    and without hooks.
  - It loads with `load_checkpoint` on the CPU.
  - Merged.
- **Ans's stacked PRs.** #2 is based on #1 and #3 on #2, so they merge in that order.
  - #1 holds only the update-count test: merged.
  - #2/#3 use a different palette from `report/palette.md` and commit figure PNGs made from partial data,
    so they are held with Omar's instructions as a comment.
- **Merging.** `gh pr merge N --merge` makes a merge commit on GitHub, so the authors' commits stay
  intact. Locally, `git merge --ff-only origin/main` then brings `main` up to date.
  - Neither merge touched `src/` or a config file. That matters because a pending Slurm task imports the
    code in this tree when it starts.

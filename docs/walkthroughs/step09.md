# Step 09: freezing the rules before any new result exists

## Big picture

From here on, the group splits the work:
- Abdou analyses;
- Muhammet evaluates on 2-1;
- Selim adds variation 2;
- Ans draws the figures.

Every one of them needs the same two things:
- **a fixed list of conditions**: which folder is which experiment, and what is finished;
- **rules written before the numbers**: how the submission is chosen, how each variation is judged,
  and exactly how the held-out evaluation runs.

A rule written after seeing the result can always be bent to fit it. A rule written before cannot.
That is why `docs/preregistration.md` was committed:
- before variation 2 has run;
- before any 2-1 number exists for a candidate checkpoint;
- before the λ = 0 runs had finished, and before anyone looked at them.

## Files

- **`.gitignore`, `docs/report_plan.md`, `docs/group/` (commit step09a).**
  - The task files are personal to-do lists shared on WhatsApp. They stay on disk in `docs/tasks/`
    for later steps but are ignored by git.
  - The report plan and the two group PDFs were committed byte-for-byte; a sha256 check confirmed
    they are unchanged.
- **`docs/conditions.md`.** One table, with every entry read from disk:
  - the condition ids (`ddqn`, `pqn`, `pqn_noln`, `pqn_lambda0`, `pqn_ln_dense`, `pqn_ln_conv`);
  - their config names and run folders;
  - their status (job ids, progress);
  - which checkpoints exist.

  Two details matter for later scripts:
  - PQN checkpoint names are "every 250k, rounded up to a whole rollout" (512 env steps). So the
    names are `step_00250368.pt`…, not round numbers.
  - A PQN `final.pt` has exactly the weights of its `step_05000192.pt`. The bytes differ only in
    the archive names inside the file.
- **`docs/preregistration.md`.** It has five parts, each with the reason it exists.
  - **(a) Submission.** Pick by S, a training number, so the held-out level never influences the
    choice. Writing down the selected seed now (seed 1) makes the choice visible before any 2-1
    number exists.
  - **(b) λ.** The rule was fixed in step 08c. This file only repeats it, unchanged.
  - **(c) LN placement.** A gap fraction f puts every arm on one scale:
    - 0 means "no better than no LN";
    - 1 means "as good as LN everywhere".

    The f thresholds are translated into S̄ values now (1.1639 and 0.9627), so the verdict is
    mechanical later.
  - **(d) Held-out protocol.**
    - A deterministic emulator plus a greedy policy gives one fixed game. So 9 of the 10 episodes
      start with a few no-ops, which shifts the timing, and the no-op counts are listed explicitly.
    - The random-policy reference gives the floor.
  - **(e) verify.py.** Run once, at the end, on the submission.
- **`src/pqn.py`, `scripts/ddqn_ref.py`.** Two lines each:
  - `commit = git_commit()` moved to the start of the run.
  - Before this, the hash was read when the run ended. A commit pushed during a long run was then
    recorded instead of the code that ran.
  - `docs/history_commit_map.txt` lists the five past runs where this happened. In each case the
    training code was the same at both commits, which was checked with `git diff` on the files a
    run imports.

## Checks run

- A search for 2-1 numbers in results, logs, episode logs and guard counts found none.
- The `verify.py` outputs that do exist are only on non-candidate models, and those never reached
  2-1.
- `torch.equal` on every weight of `final.pt` vs `step_05000192.pt`, for all 3 `pqn` seeds.
- `test_pqn.py` → `PQN_TESTS_OK`. Its test run recorded the HEAD at start.
- The permission chain was checked with `ls -ld` and `getfacl`; no permissions were changed.

# Step 13b walkthrough: theory fixes, Abdou's PR, the GIVEN numbers, a reproducible held-out summary, draft v4

## Big picture

Step 13a found what the report still lacked:
- two theory statements;
- a clear held-out protocol;
- the handout's "we changed X because we observed Y" in 7.1;
- a plain command for `summary.csv`.

Step 13b fixes each of these, then checks the 21 numbers no script can check, and whether the repository could go
public. The report text changed in six files; the code changed in one script and its test.

## 1. Abdou's PR, merged on his work

Abdou pushed one commit to PR #25's branch at 22:18 (`172c5a7`, "Restore source comment on lambda citation"). It
fixed the lint line himself, so our commit only had to add the handout form.

`omar/merge-abdou-25` starts from main and runs `git merge origin/abdou/report-revision`, so his commits stay in the
history under his name. Our one commit changes the first sentence of 7a:

> We changed λ because we observed that PQN's 0.65 was tuned only on Atari (Sec. 5.5), while Mario sometimes gives
> large, rare stage bonuses.

- **Why "tuned only on Atari" is true.** The paper's λ sweep (Fig. 6c) is on Atari-10. Its Craftax, Overcooked and
  SMAX tables use 0.5, 0.5 and 0.85.
- **What was dropped.** Omar's example also said the paper calls λ "one of its most important choices". The paper
  says only "an important design choice". The first version of the sentence was also 3 words over the cap and too
  long for lint, so the clause went.

After merging #28, GitHub marked #25 as merged too, because its head commit is now in main.

## 2. Theory fixes

Each fix is one or two sentences in the owner's section. The full old -> new list is
`docs/checks/report_changes_13b.md`.

- **Deadly triad (Sec. 1).** The old sentence called PQN's data "close to on-policy". That misses the point:
  - The targets use max_a Q, the greedy policy, while actions are ε-greedy.
  - Each rollout is reused for 8 epochs while the network changes, so later epochs train on data from an older
    network.

  So all three parts of the triad are present. Fresh data from 16 environments shrinks the off-policy gap but does
  not remove it. LayerNorm is what the theory relies on.
- **Peng's Q(λ) (Sec. 1).** Eq. 2 mixes the observed reward with max_a Q at every step. It has no
  importance-sampling ratio π(a|s)/μ(a|s) and never stops ("cuts") the trace when the behavior action differs from
  the greedy one.

  Kozuno et al.'s abstract calls such methods "non-conservative". It states the condition for convergence to an
  optimal policy: the behavior policy "slowly tracks a greedy policy". With ε-greedy on a slowly changing Q, that
  roughly holds, which is why the sentence is hedged.

  The abstract itself does not use the words "importance sampling". That half of the sentence rests on Eq. 2 and
  Peng and Williams.
- **Step counts (Sec. 3).** PQN updates in whole rollouts of 16 × 32 = 512 steps. 5,000,000 / 512 = 9,765.6, so
  the run stops after rollout 9,766, at 5,000,192 steps. The sentence's `% src` comment has three `=` expressions
  (the difference 192, the 0.004%, and 512), so the audit recomputes each from the run summaries.
- **Held-out protocol (Sec. 4).**
  - The 2-1 evaluation ran once to completion.
  - An earlier run was aborted when 8 workers oversubscribed 8 CPUs, and was never used.
  - Its 60 finished episodes equal the official ones. A greedy policy plus fixed no-op starts gives the same
    episode every time, and this match shows it.
  - The submission sentence now says the rule was fixed before any 2-1 episode, which is what
    `docs/preregistration.md` §a records.
- **Word caps.** Sec. 4 grew by 19 words. Six sentences in the same section were shortened without dropping a
  number, so it is back at its cap of 393.

## 3. The 21 GIVEN numbers

`docs/checks/given_numbers.md` has one row per number. They come from:
- the paper's Table 5 (p. 42), abstract (p. 1) and Sec. 5.5 (p. 11), read from the PDF's text;
- the authors' `pqn_atari.yaml` (fetched from GitHub; line 22 is `reward_clip: True`);
- `starter/train.py` (one environment);
- the preregistration (seed 1, checked by sha256; ddof = 1);
- design constants: the x ≤ 50 threshold, checked against the per-episode data (30/30, 0, 0), and the 2 × 2 design.

All are verified; none was wrong. One detail is open: envpool may apply `reward_clip` as sign(r) rather than a
clip. That changes no number.

## 4. `summarize_heldout.py` without Ibex

- **The old script** read one file by default and found each run's `summary.json` at the absolute path recorded in
  the per-episode file: `/ibex/user/abdaob0b/cs224-mario/runs/...`. On a laptop that path does not exist.
- **Three changes:**
  1. `--episodes` takes a list, defaulting to both per-episode files. Each file is summarized on its own, so the
     rows keep the order of the committed CSV.
  2. `role` is `supplementary` for `ddqn_g099` (prereg §k), else `main`.
  3. `run_summary()` takes the part of the recorded path after `/runs/` and looks for that run's `summary.json` in
     this repo's own `runs/` tree, which is in git. Only if that is missing does it fall back to the recorded path.
- **Tests.** One uses a made-up prefix (`/not/this/machine/.../runs/cand5m_pqn/ln_on/1/...`) and still gets
  5,000,192. Another runs the plain command and compares the output with the committed file, byte for byte.
- **Fresh clone.** The whole pipeline ran under `strace`, which logs every file a process opens. Apart from the
  shared Python environment, nothing under the Ibex checkout was opened. `criteria.csv` and `summary.csv` came out
  identical. The figures came out identical except their creation date.

## 5. Public readiness

`docs/checks/public_readiness.md` scans every commit for:
- token formats, key blocks and credential assignments;
- email addresses that are not commit authors;
- student IDs and phone numbers;
- paper PDFs.

Nothing needs a history rewrite. Two items are listed for Omar: a personal email on one commit, and the Ibex
username in many file paths.

## 6. Draft v4

- `latexmk` builds the report.
- `audit_numbers.py`: 348 OK, 21 GIVEN, 0 FAIL.
- `lint_report.py`: 0 problems, 7.99 pages before the references. Page 8 is full and Sec. 9 ends at its foot.
- Saved as `report/draft/report_draft_v4.pdf`.

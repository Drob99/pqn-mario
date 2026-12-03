# step12e handoff (written 2026-12-03 ~18:00, before CPU allocation 56786990 ends at 21:55)

The interactive CPU allocation this Claude session runs in (job 56786990, cn509-07-l, 8 CPUs, 3 days) ends on
**2026-12-03 at 21:55**. Nothing that matters lives only in it: every result is committed and pushed, and no Slurm
job is running or pending. A new session can pick up from this file and `git log`.

## Current step

- **Last finished step: step12e** (number audit + PR safety check).
  - Merged into `main` as PR #22 → **5733f6f** (code commit e56f717).
  - Status: `docs/status/step12e.md`; walkthrough: `docs/walkthroughs/step12e.md`.
- **One question to Omar is still open (from 12e):** PR #21's comment conflicts with 12e in
  `report/sections/06_claims.tex`, `07c_epochs.tex` and `report/tables/claims.tex`. Resolve them myself (keep Ans's
  prose and 12e's `% src:` comments), or ask Ans to rebase?
- **Next step (not started):** run `scripts/check_report_pr.py <N>` on each open report PR (#21, #23, #24, #25) and
  merge the safe ones. Then step 13 (Fri 08:00–13:00: integrated PDF, number audit, page count) and step 14
  (Fri 13:00–16:00: fresh-clone reproducibility check).

## Done and committed (all on origin/main = 5733f6f)

| step | what | where |
|---|---|---|
| 10b | official Ibex runs exported (ddqn, λ, epochs) | 12cdb61 |
| 11–11c | Selim's LN-placement code; Variation 2 runs; theory audit; ddqn_g099 pre-registered (§k) and run | 71e661f, 92b988f, 5adc884 |
| 11d–11i | merge rounds 1–3; main green; `scripts/analyze_conditions.py` (pre-registered verdicts → criteria.csv) | PRs #1–#10 |
| 12a | **submission fixed at 920b0df** (rule §a → pqn seed 1, `submission/final.pt` sha256 f5ff00a5…); held-out 2-1 run **once** (attempt 2 official); verify.py: 2 stages, score 40050 (reported only) | PRs #11, #12, #15 |
| 12a | replications moved: `results/replication/{abdou,muhammet,selim}/` | PRs #13, #14, #6 |
| 12b | submission package, held-out label fix, run hardware, diagnostics | PR #17 |
| 12c | data freeze 83384c9 (ddqn_g099 export + held-out of its finals, criteria.csv, Fig. 1b); first full report draft | PRs #18, #19 |
| 12d | draft cleanup (7.77 pages; no data change) | PR #20 |
| 12e | `scripts/audit_numbers.py` (342 OK, 21 GIVEN, 0 FAIL), `scripts/check_report_pr.py`; eval_heldout.sbatch frozen | PR #22 |

Every condition's runs are complete and exported: `results/data/` holds ddqn, pqn, pqn_noln, λ = 0/0.35/0.5/0.9/1,
E = 2/4, ln_dense, ln_conv and ddqn_g099 (3 seeds each), with `runs/**/summary.json` committed.

## Slurm jobs

**None running or pending** (`squeue -u $USER` at 17:53 shows only this allocation). The last jobs, all finished:

| job | what | state | output |
|---|---|---|---|
| 56941287_0–2 | ddqn_g099 (supplementary DDQN, γ = 0.99), 5M steps | COMPLETED 0:0, ended 05:09 / 05:20 / 06:10 on 12-03 | `runs/ddqn_g099/<seed>/`, logs `runs/ddqn_g099/ddqn_g099-56941287_<i>.out` |
| 56936209_0–5 | Variation 2 (pqn_ln_dense, pqn_ln_conv) | COMPLETED 0:0 on 12-02 | `runs/var_lnplace/ln_{dense,conv}/<seed>/`, logs `runs/var_lnplace/var_lnplace-56936209_<i>.out` |

The held-out evaluation is **frozen and must never be re-run** (`slurm/eval_heldout.sbatch` says so); its outputs are
in `results/heldout/`.

## Open pull requests (at 17:53, all MERGEABLE on GitHub; none checked with check_report_pr.py yet)

| PR | owner | branch @ head | title |
|---|---|---|---|
| #21 | Ans | ans/report-sections @ c24b9bf | Sec. 6 and Sec. 7.3 (conflicts with 12e's comment rewrite: see the open question) |
| #23 | Selim | selim/report-revision @ c3f4ebd | his report sections |
| #24 | Muhammet | muhammet/report-results @ 796a582 | results section |
| #25 | Abdou | abdou/report-revision @ 5c49ffd | his report sections |

## Local state that is not in git

- **Main checkout** `/ibex/user/abdaob0b/cs224-mario`: on `main` = origin/main, clean (only git-ignored run data and
  checkpoints under `runs/`).
- **Worktrees** under `.claude/worktrees/`: all heads are merged into main; none has uncommitted tracked changes.
  `omar-step12c` holds three untracked preview PNGs (`results/figures/fig{1,2,3}_*.png`, 10:41). They are left out
  on purpose: figure PNGs are never committed (Omar, step 11d). Worktrees can be removed with
  `git worktree remove <path>` once nobody needs them.
- `gh` is logged in (account Drob99), installed at `~/.local/bin/gh`.

## How to resume

1. Get a new allocation from a login node (no heavy work on login nodes):
   `srun --pty --time=8:00:00 --cpus-per-task=8 --mem=32G bash -l`.
   TeX Live comes from the module noted in the memory file "Report build on Ibex".
2. `cd /ibex/user/abdaob0b/cs224-mario && git pull --ff-only && source scripts/env.sh`.
3. Check: `squeue -u $USER`; `gh pr list --repo Drob99/pqn-mario`; `git log --oneline -5`.
4. Re-read `docs/status/step12e.md` (open question above) and `docs/report_plan.md` (timeline).

## What remains (from docs/report_plan.md)

| when | what | who |
|---|---|---|
| Thu 3 Dec, 21:00 | all sections drafted with final numbers; §8 lines and §9 bullets sent | everyone |
| tonight | check_report_pr.py on #21, #23, #24, #25; merge the SAFE ones; resolve #21's comment conflicts (per Omar's answer) | Omar |
| Fri 4 Dec, 08:00–13:00 | integrated PDF, number audit (`scripts/audit_numbers.py`), page count ≤ 8 (step 13) | Omar |
| Fri 4 Dec, 13:00–16:00 | fresh-clone reproducibility check (step 14) | Omar |
| Fri 4 Dec, 15:00–17:30 | everyone reads the PDF; typos to Omar | everyone |
| Fri 4 Dec, 21:00 / 22:00 | freeze / submit on Blackboard (deadline 23:59) | Omar |

The open item from 12a ("submission/pqn_net.py missing for a self-contained hand-in") is resolved: origin/main has
`submission/agent.py`, `submission/final.pt` and `submission/pqn_net.py` (checked 2026-12-03 ~18:00).

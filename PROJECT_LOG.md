# PROJECT_LOG

Running log of decisions and results. One entry per step, newest at the bottom.

---

## step00 — repository, environment and starter checks (2026-11-30)

**Goal.** Set up the repo on Ibex, install the pinned environment, and confirm that the unchanged
starter code runs and that `pretrained.pt` clears at least 2 stages.

**Decisions.**
- The repo lives in `/ibex/user/abdaob0b/cs224-mario`. The KSL docs recommend `/ibex/user` for job
  input/output and checkpoints, and say not to put environments in `/home` (see `docs/ibex_notes.md` §5).
  `/ibex/user` is not described as backed up, so the repo should also be pushed to a remote (open
  question for Omar).
- `starter/` is an exact copy of the zip's `final_project/`. All 10 files match by sha256. Everything
  we write goes in `src/` and `scripts/` and imports from `starter/`.
- The `.venv` is at the repo root. It uses Python 3.13.18 from `uv venv --python 3.13` and the
  README's two install commands, with `--find-links starter/wheels`. `requirements.lock.txt` records
  the exact resolved versions (38 packages).
- `.gitignore` ignores `.venv/`, `runs/**` except `summary.json` and `summary.csv`, and `*.pt` except
  `starter/pretrained.pt`. It also ignores the course zip, which is redundant with `starter/`.

**Expected.** All three README checks pass. `verify.py pretrained.pt` reports `STAGES CLEARED >= 2`,
because the README says the checkpoint clears 1-1 and 1-2. A result of 0 or 1 would mean the
environment differs from the course's, for example the wrong nes-py build.

**Observed** (CPU-only node cn504-24, Slurm job 56766110, 8 CPUs, 32 GB, no GPU):

| Check (run in `starter/`) | Output | Wall time |
|---|---|---|
| `python mario_env.py` | `MARIO_ENV_OK` | 0.49 s |
| `python ddqn.py` | 4 sanity checks passed (QNet, ReplayBuffer, DDQN target, Agent) | 7.56 s |
| `python verify.py pretrained.pt` | `STAGES CLEARED: 2`, `GAME SCORE: 38650` | 4.60 s, peak RSS 750 MB |

`verify.py` gave the same numbers on a second run, so it is deterministic. It calls
`seed_everything(0)` and forces CPU. CUDA was not tested, because this node has no GPU
(`torch.cuda.is_available() == False`). That is left for the first GPU allocation.

**Claims vs. reality.** The prediction held: 2 stages cleared, as the README says.

**Wall-clock note.** The two `uv pip install` commands took 5 min 10 s and 5 min 29 s. Most of that
was downloading to and copying onto WekaIO, since uv cannot hardlink from its cache in `/home`.

# Selim Replication Handoff

## Big Picture

Omar merged the LayerNorm-placement implementation into `main` and launched the official Variation 2 runs on Ibex. Selim's earlier KW61145 runs are therefore preserved separately as a replication on different hardware, not as inputs to the official verdict. Keeping them under `results/replication/selim_kw61145/` prevents accidental mixing with official `runs/`, `results/data/`, or `results/analysis/` artifacts.

## Branch and Source

The branch `selim/replication` starts from `origin/main` at `9709a48`, after Omar's cherry-picked merge of the placement code. The replication artifacts were copied from `origin/selim/ln-placement`; no implementation commit was cherry-picked.

Only these tracked sources were copied:

- Six `runs/var_lnplace/*/*/summary.json` files.
- Twelve `results/data/var_lnplace/**/*.csv.gz` files.
- `results/analysis/ln_placement_scores.csv`.
- `results/analysis/ln_placement_verdicts.csv`.

Their destination mirrors the source hierarchy below `results/replication/selim_kw61145/`.

## Provenance README

`results/replication/selim_kw61145/README.md` records the workstation, software, training commit, run date, reconstructed start and finish times, throughput, budget, and replication-only status. It also maps every copied artifact and states that checkpoints are excluded.

## Verification

The handoff verifies:

- Six summaries, twelve compressed logs, and two analysis CSVs are present.
- Every copied artifact is byte-identical to its source on `origin/selim/ln-placement`.
- All summaries record commit `1caa441`, 5,000,192 steps, no non-finite stop, and host `KW61145`.
- No checkpoint is present.
- No forbidden path differs from `origin/main`: `src/`, `scripts/`, `runs/`, `results/data/`, `results/analysis/`, `docs/conditions.md`, and `PROJECT_LOG.md` remain untouched.
- `starter/` remains unchanged from step 00.

The replication values are descriptive only. Omar's official Ibex runs remain the source for the combined criteria table and report verdicts.

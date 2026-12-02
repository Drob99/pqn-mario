# Selim KW61145 LayerNorm Placement Replication

This directory preserves Selim's LayerNorm-placement runs from the KW61145 virtual workstation as a hardware replication. These runs are not used for the project's official preregistered verdicts; Omar's Ibex runs are the official source. The replication is retained to make the independent execution, raw logs, and comparison reproducible.

## Provenance

- Machine: `KW61145`
- CPU: Intel Xeon Gold 6242 at 2.80 GHz, 64 CPUs visible
- GPUs: four NVIDIA RTX A6000 GPUs
- Software: Python 3.13.18, PyTorch 2.14.1+cu126
- Training commit: `1caa441b22720a0d461b5ecf20d4fe688737691f`
- Run date: December 2, 2026, Riyadh time
- Run window: approximately 03:39:55 to 08:56:55
- Budget: 5,000,192 environment steps per run, three seeds per condition
- Held-out evaluation: not run

The start times below are reconstructed from each summary file's completion time minus its recorded `wall_clock_s`. Four runs started together; the remaining two conv-only seeds started when GPUs 0 and 1 became free.

## Runs

| Condition | Seed | Start | Finish | Steps per second | Stopped early |
|---|---:|---:|---:|---:|---|
| Dense-only LN | 0 | 03:39:56 | 06:24:05 | 507.7 | No |
| Dense-only LN | 1 | 03:39:55 | 06:20:23 | 519.4 | No |
| Dense-only LN | 2 | 03:39:56 | 06:24:45 | 505.6 | No |
| Conv-only LN | 0 | 03:39:56 | 06:27:07 | 498.5 | No |
| Conv-only LN | 1 | 06:24:11 | 08:56:55 | 545.7 | No |
| Conv-only LN | 2 | 06:20:29 | 08:55:07 | 539.0 | No |

Every run recorded `stopped_nonfinite_at=null`, zero held-out guard events, and the same training commit.

## Replication Result

The score is mean stages cleared per training episode over the final 500,000 environment steps. These values describe the KW61145 replication only and do not replace the official Ibex analysis.

| Condition | Mean score | Gap fraction | Replication classification |
|---|---:|---:|---|
| LN everywhere, published reference | 1.2646 | 1.0000 | Reference |
| Dense-only LN | 1.0830 | 0.5488 | Partial |
| Conv-only LN | 0.8647 | 0.0065 | Does not deliver the gain |
| No LN, published reference | 0.8620 | 0.0000 | Reference |

## Contents

- `runs/var_lnplace/`: six `summary.json` files with configuration, provenance, throughput, and completion metadata.
- `data/var_lnplace/`: gzipped `episodes.csv` and `updates.csv` for all six runs.
- `analysis/ln_placement_scores.csv`: per-seed final-500k scores.
- `analysis/ln_placement_verdicts.csv`: replication gap fractions and rule outputs.

Checkpoints are intentionally excluded. No `.pt` file belongs in Git.

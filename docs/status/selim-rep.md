STATUS REPORT — selim-rep

Goal of this step:
Preserve Selim's KW61145 LayerNorm-placement runs as an isolated hardware replication after the placement code was merged into main.

What I built:
- `results/replication/selim_kw61145/README.md`: provenance, run timing, throughput, artifact map, and replication-only warning.
- `results/replication/selim_kw61145/runs/`: six copied run summaries.
- `results/replication/selim_kw61145/data/`: twelve copied compressed training logs.
- `results/replication/selim_kw61145/analysis/`: copied per-seed scores and comparison outputs.
- `docs/walkthroughs/selim-rep.md`: artifact flow, isolation rationale, and verification.

How I verified it:
- Counted 6 summaries, 12 compressed logs, and 2 analysis CSVs.
- Compared every copied artifact byte-for-byte with `origin/selim/ln-placement`.
- Validated summary host, commit, completed step count, and non-finite-stop fields.
- Checked that no `.pt` file is present.
- Checked the diff against `origin/main` for every forbidden path.
- Ran `git diff --stat 0caf77d -- starter/`; output was empty.

Results / measurements:
- Six runs completed at 5,000,192 steps each on KW61145.
- Throughput range: 498.5 to 545.7 steps/s.
- Dense-only replication gap fraction: 0.5488, classified partial.
- Conv-only replication gap fraction: 0.0065, classified does not deliver the gain.

Expected vs. observed:
Expected the copied artifacts to reproduce the original KW61145 replication exactly; byte comparisons and recalculation checks passed. These values are not used for official verdicts.

Surprises / risks:
Original summary JSON files do not record wall-clock timestamps. README start times are reconstructed from preserved file completion times and recorded durations.

Questions for Omar:
None.

Suggested next step:
Review and merge the isolated replication PR; continue using the official Ibex artifacts for report verdicts.

Walkthrough:
`docs/walkthroughs/selim-rep.md`

Commit:
Omitted from the file copy; reported in the chat status after commit.

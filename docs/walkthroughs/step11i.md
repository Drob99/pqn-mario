# Step 11i: scripts/analyze_conditions.py, the verdict machine

## Big picture

Every claim in the report of the form "X beats Y" must come from a rule written down **before** the result
existed (docs/preregistration.md), applied the same way every time. This step writes the one script that
does that: it reads the official export on `main` and writes `results/analysis/criteria.csv`, one row per
pre-registered comparison. Ans's claims table (§6) and figures read that file in ans-04.

Tonight it is only tested. The official `criteria.csv` is produced in step 12b, after the last two
conditions (`var_lnplace`, `ddqn_g099`) are exported. Until then their rows say "data pending".

```
results/data/<path>/<seed>/episodes.csv.gz ─┐
runs/<path>/<seed>/summary.json ────────────┼─> S per seed ─> rule per comparison ─> criteria.csv
docs/preregistration.md (read by hand) ─────┘   (facts())      (08a / gap f / descriptive)
```

## What the preregistration actually asks for

The handoff called §b "LN ablation, (b) mean difference > 0.0599". The file says otherwise:
- §b is **Variation 1** (`pqn` vs `pqn_lambda0`).
- (b) is a formula: S̄_arm − S̄_ref > max(spread_arm, spread_ref), where spread = max − min of the 3 seeds.
- 0.0599 is that formula evaluated for the LN ablation (`pqn` vs `pqn_noln`). The larger spread is
  LN-off's, 0.8922 − 0.8323 (PROJECT_LOG step 08a). So the script computes the threshold from the data and
  never hard-codes it.

The rows, in order:

| comparison | rule | where it is written |
|---|---|---|
| `ablation_ln`: pqn vs pqn_noln | 08a, one-sided | step07c-amend (f3a7998); §b and §c refer to it |
| `var1_lambda`: pqn vs pqn_lambda0 | 08a, one-sided | §b |
| `var2_gap_ln_dense`, `var2_gap_ln_conv` | gap fraction f | §c |
| `var2_08a_ln_dense`: ln_dense vs pqn_noln | 08a, one-sided | §c "also reported" (dense only) |
| `expB_lambda{0,035,050,090,100}` vs pqn | 08a, two-sided | §f |
| `expC_epochs{2,4}` vs pqn | 08a, two-sided | §g |
| `suppl_ddqn_g099` vs pqn | numbers only, no verdict | §k |

Not rows, because they are not comparisons: §f's "λ with the highest S̄", §g's wall-clock curves and
§k's clear share (all descriptive).

## scripts/analyze_conditions.py, in reading order

**Imports.** `facts` from `scripts/analyse_cand5m.py` is the step-08a S function that produced every S so
far. Reusing it, rather than writing S again, guarantees that the new numbers equal the old ones (checked
below). `PATHS` comes from Ans's `make_figures.py`, so the analysis and the figures cannot disagree about
where a condition lives. `test_figures` already checks that map against docs/conditions.md.

**`AnalysisConfig`.** The input and output paths and the two §c thresholds. These are the only numbers
that are not derived from the data.

**`COMPARISONS`.** The table above as data: name, arm, reference, kind, section and the verdict sentences,
copied word for word from the preregistration. One sentence is not in the file: §c asks for the 08a
criterion for ln_dense but gives no wording, so I used the §b pattern ("… > …" / "… not shown better than
…"). Abdou should check it.

**`read_episodes_gz`.** The export is gzipped. The repo's `read_csv` opens plain files only, so this is
the same three lines with `gzip.open`, and the same column types (`end` stays text, because `facts()`
counts 2-1 guard events from it).

**`condition_S`.** S for seeds 0, 1, 2, or the reason there is none:
- a missing log or summary gives "data pending";
- `total_env_steps` below 5M gives no verdict (§i: an unfinished run is reported with its steps and gets
  no verdict; §k: no S from a partial run).

`facts()` also asserts that the guard events counted in the log equal the summary's. So a log and a
summary from different runs cannot be paired silently.

**`criterion_08a`.** The 08a rule for one direction, with seeds paired s with s (conditions.md, "Seeds"):
- (a) all three pairs ordered in that direction;
- (b) the difference of means, in that direction, strictly above the larger spread.

`pairs_ordered` is how many of the 3 pairs are ordered that way.

**Two-sided rows (§f, §g)** test the direction of the mean difference only. That is enough: "X beats pqn"
needs S̄_X > S̄_pqn (otherwise (b) fails), and "pqn beats X" needs the opposite. So at most one can hold, as
the preregistration notes, and the only candidate is the sign of the difference. If neither holds, the
verdict is "no difference by our criterion".

**`gap_verdict` and the f branch of `compare`.** f = (S̄_arm − S̄_noln) / (S̄_pqn − S̄_noln). The §c table
is inclusive at both ends: f ≥ 0.75 is "most of the gain", f ≤ 0.25 is "does not deliver", anything
between is "partial". If S̄_pqn = S̄_noln, the denominator is 0 and f does not exist; the row says so
instead of dividing by zero. For f rows, `reference` is `pqn_noln` (S_ref_* are its numbers); pqn's numbers
are in the `ablation_ln` row.

**`analyze`.** Loads each condition once, then fills one row per comparison. The S columns are filled for
whichever side has data, even when the verdict is pending, so Ans can already see the available numbers.
Numbers are written with 6 decimals; every comparison uses the unrounded values.

## Tests (tests/test_analyze_conditions.py)

Each synthetic run has two episodes: one at the end, inside the last-500k window, with `stages_cleared` =
the wanted S, and one at env step 1000 with 9 stages. If the window were wrong, every mean would move
towards 9. Hand-computed cases:
- (a) without (b): pqn 1.0/1.1/1.2 vs noln 0.9/1.0/1.1. All pairs are ordered, but 0.1 < spread 0.2, so
  "LN-on not shown better".
- With pqn = 1 and noln = 0, f equals S_arm. 0.75 gives "most of the gain", 0.25 gives "does not
  deliver", and 0.5 gives "partial". These values are exact in binary floating point, so the boundary is
  really tested. A negative check (strict `>`/`<` swapped in) makes this test fail.
- S̄_pqn = S̄_noln: "f undefined", no crash.
- Missing `ddqn_g099`: "data pending", with the reference numbers still filled. An unfinished λ = 1 run
  (4M steps) gives the §i "no verdict" message.
- Two-sided: λ = 1 far below gives "0.65 beats λ=1"; E = 2 above gives "E=2 beats E=8"; equal means give
  "no difference".

## Cross-checks on real data

1. On the current export, pqn S = 1.2404 / 1.2826 / 1.2706 and E = 2 S = 1.2563 / 1.3147 / 1.3155, equal to
   step 08a and Ans's table. §b and §f(λ = 0) agree, as §f says they must.
2. On Abdou's replication λ data (his branch, extracted read-only, with main's pqn as reference): all 15 S
   values equal his `lambda_sweep_scores.csv` exactly, and all verdicts equal his. His script was written
   independently, so this is a real second implementation agreeing.
3. Replication vs official S per λ and seed: descriptive only. The seed means differ by −0.09 to +0.04, and
   single seeds by up to 0.34 (λ = 1). This is a reminder of how much 3 seeds can move.

# Step 16c walkthrough: the λ-schedule work merged, data freeze 2, report v1.1

## Big picture

After the v1.0 tag, Muhammet's runs of a staged λ schedule finished with all 3 seeds. Omar chose to bring them into
the report as a post hoc result. That needs three things, done in this order:
1. merge the code without changing any existing condition;
2. add the new runs to the frozen data without touching any existing row;
3. report them in the handout form, inside 8 pages.

v1.0-submission was not moved.

## 1. Inventory

- Commits on muhammet/changing-lambda: 8b2ceaa, 728478e, 0ccc75e, 25b930e, all by Muhammet Annayev.
- STAGED (`lam=1.0`, knots (300k, 0.65), (4M, 0.65), (4.5M, 0); linear interpolation; λ fixed within each
  rollout): 3/3 seeds at 5,000,192 steps, 0 non-finite updates, 0 guard events. It ran from 8b2ceaa, whose parent
  27f9a68 is an ancestor of main; 8b2ceaa adds only his files. INCLUDED.
- LINEAR, COSINE and NORMAL ramps to 0.65 (by 1M steps; the normal one draws λ per rollout from a normal around
  0.65, σ 0.25 -> 0.02 over 1M, truncated to [0.30, 1.00]): still running or pending. NOT INCLUDED.
- Decay-to-0 linear and cosine (lambda_decay tasks 3–8): never submitted. NOT INCLUDED.
- We could not read his run folders, because /ibex/user/annayem has no ACL for us. So final.pt for the staged seeds
  is not verified, and diagnostics.csv has no checkpoint rows for them (the agreed fallback).

## 2. Code merge and proofs

`rollout_lambda` returns `cfg.lam` when there is no schedule, so the constant-λ path calls `lambda_returns` exactly
as before. The proofs:
- (i) `lambda_returns`, new path vs. v1.0-submission: 64 cases (4 shapes × 4 done patterns × 4 λ), all
  `torch.equal`.
- (ii) A 3-update CPU run of `pqn_mario` with seed 7 in both trees: 18 weight tensors `torch.equal`,
  `episodes.csv` identical, and `updates.csv` identical except the new `lambda` column.
- (iii) Tests: 15/15, plus test_pqn and test_vec_env.
- (iv) `export_data.py` re-export: no existing file under results/data changed.
- (v) sha256 of submission/agent.py, pqn_net.py and final.pt equal to v1.0-submission.

## 3. Data freeze 2

- The staged data moved to `results/data/lambda_schedules/staged/<seed>/`, with summaries in
  `runs/lambda_schedules/staged/`. His HTML plots moved to `results/exploratory/`.
- New condition id `pqn_lambda_staged`, added to `PATHS`, the palette (both files) and `docs/conditions.md`.
- criteria.csv: 1 new row (`posthoc_lambda_staged`, two-sided rule, "post hoc (not pre-registered)"). Result:
  1.0135 vs. 1.2646, 3/3 pairs, (a) and (b) hold, so 0.65 beats the staged schedule.
- diagnostics.csv: 12 new rows (training log only). Re-running the builder on this CPU changed 11 existing
  checkpoint rows in the float32 last digits (relative difference ≤ 3e-7), so the frozen values were kept and only
  the new rows were added.
- run_hardware.csv: 3 new rows (A100).

## 4. Report

See docs/checks/report_changes_16c.md. Fig. 3a gets the schedule as a horizontal line, because a schedule has no
single λ. The legend keeps its two rows, so the figure height is unchanged. The body is 8.00 pages before the
references.

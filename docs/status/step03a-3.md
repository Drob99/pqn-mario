```
STATUS REPORT — step03a-3
Goal of this step:
  Make the PQN smoke runs and the DDQN reference submittable, verify them on CPU, and submit both
  (approved: exactly these two submissions). Add raw-unit |Q| vs. r_max/(1-gamma) and guard counts.

What I built:
  scripts/train_pqn.py     CLI over PQNConfig; SMOKE_GRID maps array index -> run; --print-grid
  scripts/ddqn_ref.py      starter train_agent unchanged (module attributes); make_env swapped for
                           LoggedEpisodes(HeldOutGuard(LifeInfo(make_env))); starter evaluation off
  slurm/pqn_smoke.sbatch   array 0-5, 1 A100 + 16 CPUs, 64 GB, 20 min (2x the 9.3 min estimate)
  slurm/ddqn_ref.sbatch    1 A100 + 4 CPUs, 32 GB, 3 h 45 min (2x the 107 min estimate)
  src/pqn.py               EpisodeLog shared by PQN and DDQN (start/record/step), end-cause counts,
                           guard_events + q_bound_raw in summary.json, q_abs_max_raw + q_bound_raw in updates.csv
  PROJECT_LOG.md           Omar's 03a-2 decisions, bound, CPU checks, job IDs + submit time, task table

How I verified it (cn509-07-l, CPU):
  python scripts/test_pqn.py -> PQN_TESTS_OK, same numbers as before the refactor (td_loss 0.6625, 16/24 episodes)
  index -> config for all 6 indices (config_from_args):
    0 runs/pqn_smoke/ln_on_rs15/0   LN on  scale 0.0667     3 runs/pqn_smoke/ln_off_rs15/1  LN off scale 0.0667
    1 runs/pqn_smoke/ln_off_rs15/0  LN off scale 0.0667     4 runs/pqn_smoke/ln_on_rs1/0    LN on  scale 1.0
    2 runs/pqn_smoke/ln_on_rs15/1   LN on  scale 0.0667     5 runs/pqn_smoke/ln_off_rs1/0   LN off scale 1.0
  python scripts/train_pqn.py --array-index 1 --total-env-steps 2000 --experiment test_pqn_cli
    -> 2,048 steps, 14 stall kills, guard_events 0, q_bound_raw 1200, 566 steps/s (CPU network)
  python scripts/ddqn_ref.py --total-env-steps 2000 --experiment test_ddqn_ref
    -> 2,000 steps, 5 stall kills + 3 game overs, same episodes.csv columns, final.pt saved
       (no learning: starter min_buffer_size 5,000 > 2,000)
  sbatch --test-only on both -> accepted (estimate 2026-12-02 13:33)
  git diff --stat 83456df -- starter/  -> empty

Results / measurements:
  Submitted 2026-11-30 22:40:45 from cn509-07-l at commit c116ab3:
    56790763  pqn_smoke array 0-5   PENDING (Priority)
    56790764  ddqn_ref              PENDING (Priority)
  Outputs: runs/pqn_smoke/pqn_smoke-56790763_<task>.out, runs/pqn_smoke/<name>/<seed>/;
           runs/ddqn_ref/ddqn_ref-56790764.out, runs/ddqn_ref/0/
  |Q| bound: r_max/(1-gamma) = 12/0.01 = 1,200 raw (80 at scale 1/15); +500 per stage outside it (<= 4 stages).

Expected vs. observed:
  Prediction (LN-off: more max|Q| growth in raw units, less stable TD loss, lower max_x; no certain
  divergence) is tested in 03b, from these runs.

Surprises / risks:
  - PQN walltime 20 min has only 2x over an estimate that ignored per-step Python bookkeeping;
    below ~833 steps/s a task times out (checkpoints every 250k; no resume yet).
  - The DDQN reference requests 3.75 GPU-h (over the 1 GPU-h ask threshold; approved in the prompt).
  - ~237 lines added (scripts 148, sbatch 41, pqn.py net +48), above ~200.

Questions for Omar:
  1. If a PQN task times out, resubmit that task with a longer walltime (e.g. 45 min), or add resume
     from checkpoint first?

Suggested next step: 03b, analyse the smoke runs (|Q| raw vs. bound, TD loss, max_x vs. DDQN reference).

Walkthrough:             docs/walkthroughs/step03a-3.md
Commit:                  the commit that adds this file. A file cannot contain its own commit's
                         hash, so look it up: git log -1 --format=%h -- docs/status/step03a-3.md
```

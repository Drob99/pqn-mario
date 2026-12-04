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

---

## step01 — vectorised env, correctness tests, throughput on 8 CPUs; A100 job queued (2026-11-30)

**Housekeeping** (its commit changed only the project rules file, which is no longer tracked; it was
removed in the step08d history rewrite):
- Repo-local git identity is now Omar Bahaeldin Abdalla <omar.abdalla.1@kaust.edu.sa>.
- `UV_CACHE_DIR=/ibex/user/$USER/.cache/uv` added to `~/.bashrc` (backup at
  `/ibex/user/abdaob0b/.bashrc.bak-2026-11-30`). The old cache in /home was deleted: home quota went
  from 10017M to 649M.
- CLAUDE.md starter rules replaced as requested. No git remote yet (Omar chose to skip it).

**Decisions.**
- **Auto-reset mode: SAME_STEP.** Gymnasium's default on our env is NEXT_STEP (confirmed by test). In
  that mode the step after an episode ends is a dummy step: the action is ignored and the reward is
  0. With 128 envs we would have to mask those steps out of the replay buffer and out of the step
  budget. In SAME_STEP mode every vector step is N real transitions. The one rule is that s' of a
  finished env comes from `infos['final_obs']` (`real_next_obs`). This matters for DRND/RND,
  which compute the intrinsic reward on s'.
- **Lives: LifeInfo wrapper.** `info['life']` is one step late on some deaths (2 of 600 steps in
  test a). The wrapper reads `current_life(env)` inside the worker and applies `train.py`'s rule.
- **Workers use `forkserver`**, because forking a parent that has already initialised CUDA is unsafe.
- **Scheduler limits.** Ibex caps CPUs per GPU (V100: 12 hard / 6 soft; A100: 16), and
  `--test-only` start estimates were about 40 h ahead. The GPU part therefore went to an sbatch job
  (56770543: 1 A100, 16 CPUs) instead of an interactive allocation. See `docs/ibex_notes.md` §2.

**Expected.** Throughput grows linearly in N up to the number of allocated physical cores, then flat.

**Observed** (cn504-24, AMD EPYC 9655, 8 CPUs, 1 thread per core, Slurm job 56766110):

| N envs | total steps | wall (s) | steps/s | per env | speed-up | CPU util |
|---|---|---|---|---|---|---|
| 1 | 20,000 | 37.6 | 532 | 532 | 1.00× | 0.13 |
| 4 | 20,000 | 10.5 | 1,900 | 475 | 3.57× | 0.45 |
| 8 | 20,000 | 8.9 | 2,259 | 282 | 4.24× | 0.54 |

**Claims vs. reality.** Partly wrong. Scaling is near linear up to 4 envs (89% of ideal) but already
bends at N = 8 = cores (53% of ideal). CPU utilisation is only 0.54, so the cores are not all busy.
The bottleneck is not raw CPU, at least not on all cores. **Unverified hypothesis:** the single
parent process and the synchronous step barrier (every vector step waits for the slowest worker).
The 16-CPU A100 run (1, 8, 16, 32 envs) will show whether more cores help.

**Reward scale, random play** (shaped=True, 16 envs, 50,000 steps, `results/smoke/reward_stats_cpus8.json`):
- Per-step reward: min -30, p5 -1, median 4, mean 3.5, p95 11, max 12. Rewards > 100: **0**. Random
  play never clears 1-1, so the +500 stage bonus never appears. Its scale is about 40× the largest
  normal step reward.
- Reward on the step a life is lost: n = 191, mean -13.2, range -30 to -6. That is -25 plus the
  step's movement and time terms; the penalty lands on the same step because animations are skipped.
- Reward on a stall kill (15 steps without moving right): n = 211, mean -15.7, range -22 to -15.
- Episodes: 236, of which 211 (89%) ended by stall kill and 25 by game over. Length: median 187,
  p5 100, p95 341, range 39 to 495.
- Furthest x: 899 in 1-1 (median episode max 597). No stage cleared.
- **Quirk:** after the last life is lost, the episode sometimes terminates one step later. That
  extra step has a reward of about -15. It shows up only at game over.

---

## step01b — A100 benchmark (job 56770543) and num_envs choice (2026-11-30)

**Job.** 1 A100-SXM4-80GB, 16 CPUs (AMD EPYC 7713P, 1 thread per core), node gpu203-23-r.
- Submitted 17:29:04, started 17:43:14: **queue wait 14 min 10 s** (`sacct`). The `--test-only`
  estimate had said about 40 h.
- Ran 2 min 6 s. Commit d288d46.
- CUDA check passed: 4096² fp32 matmul in 8.8 ms (15.6 TFLOP/s), max |GPU − CPU| on 64 rows
  7.6e-4, peak GPU memory 277 MB.

**Throughput, random actions, 20,000 env steps per row:**

| host (CPUs) | N | steps/s | per env | speed-up vs N=1 | CPU util |
|---|---|---|---|---|---|
| CPU node, EPYC 9655 (8) | 1 | 532 | 532 | 1.00× | 0.13 |
| | 4 | 1,900 | 475 | 3.57× | 0.45 |
| | 8 | 2,259 | 282 | 4.24× | 0.54 |
| A100 node, EPYC 7713P (16) | 1 | 320 | 320 | 1.00× | 0.06 |
| | 8 | 2,041 | 255 | 6.37× | 0.41 |
| | 16 | **2,327** | 145 | 7.26× | 0.48 |
| | 32 | 2,227 | 70 | 6.95× | 0.47 |

**Decision: num_envs = 16 per training job (1 A100 + 16 CPUs).** Rule: the smallest N that reaches
≥ 90% of the best total steps/s on 16 CPUs. Best = 2,327 (N = 16), so the threshold is 2,094.
N = 8 gives 2,041 (88%, just short), so N = 16. Only N ∈ {1, 8, 16, 32} were measured, so an N
between 8 and 16 might also qualify.

**Claims vs. reality.**
- The prediction (linear up to the core count, then flat) is wrong on both hosts. Throughput levels
  off at about 2.2–2.3k steps/s whether 8 or 16 cores are allocated, and the cores are less than
  half busy. The single-env rates differ by 1.7× between the two CPUs, yet the plateaus are nearly
  equal. That points to a limit outside emulation, most likely the parent process (IPC and the
  synchronous barrier). Still unverified, but now better supported.
- Practical consequence: with this vector env, more CPUs do not buy more env throughput. About
  2.3k steps/s is our current ceiling per job.
- The random-play reward statistics are identical to the 8-CPU run (same seed): determinism holds
  across machines.

---

## step02a — DDQN baseline throughput and learner timings (2026-11-30)

**Prediction, written before running.** The starter DDQN, trained from scratch with 1 env, runs
**below the 1-env throughput of 532 steps/s**, and `agent.learn` takes **more than half** of its
wall time, because it does one gradient step (batch 32) per env step.

What would count against it: steps/s ≥ 532, or `env.step` taking more time than `agent.learn`.
Note that 532 steps/s was measured on the EPYC 9655 CPU node. The A100 node's CPU gives only
320 steps/s for 1 env, so the comparison on the A100 node is against 320.

**Observed** (job 56771672, A100-SXM4-80GB, AMD EPYC 7713P, 4 CPUs, node gpu202-02-r, commit 30ec403):
- Submitted 17:53:21, started 18:23:55: **queue wait 30 min 34 s**. Ran 11 min 28 s.
- **DDQN baseline**, starter `train_agent`, from scratch, 50,000 env steps (45,001 gradient steps):
  **155.8 steps/s** unprofiled (321.0 s); 142.2 steps/s with cProfile (351.6 s).
- Peak GPU memory: `torch.cuda.max_memory_allocated` 378.9 MB; `nvidia-smi` shows the process
  holding 1,226 MiB (CUDA context + cache).
- cProfile cumulative seconds of `train_agent`'s direct callees:

| callee | seconds | % of profiled wall |
|---|---|---|
| `agent.learn` | 174.3 | 49.6 |
| `env.step` | 157.4 | 44.8 |
| `agent.select_action` | 58.7 | 16.7 |
| `agent.store` | 9.6 | 2.7 |

  **These sum to 400 s = 114% of the 351.6 s wall, which is impossible for a single-threaded loop.**
  The split is therefore not trustworthy as absolute numbers (cause unknown; possibly how cProfile
  on Python 3.13 / sys.monitoring attributes time). The per-call values are individually plausible:
  - `env.step`: 3.1 ms, matching the A100 node's 1-env rate of 320 steps/s;
  - `learn`: 3.9 ms per gradient step;
  - `select_action`: 1.2 ms (GPU forward + `.item()` sync).
- **Learner timings**, median of 50, one Adam update of the MarioQNet online branch:

| batch | 32 | 128 | 256 | 1024 | 4096 |
|---|---|---|---|---|---|
| ms | 1.61 | 1.78 | 1.90 | 4.74 | 17.02 |

  10 target-network forwards at batch 1024: **16.50 ms**. Up to batch 256 the update costs about
  the same (~1.6–1.9 ms); kernel-launch overhead dominates, not arithmetic.

**Claims vs. reality.**
- Part 1 holds: 155.8 steps/s is below 532 (the CPU node) and below 320 (this node's 1-env rate);
  learning roughly halves the env-only speed.
- Part 2, "learn > half the time", is **not confirmed**: cProfile gives 49.6%, but the split
  overcounts, so neither yes nor no is supported.
- A cleaner check for step02b, from separate measurements: env 3.1 ms + learn ~3.9 ms +
  select_action ~1.2 ms ≈ 8.2 ms per step. That is close to the measured 6.4 ms per step
  unprofiled, but the parts are inflated by profiling. Learn is roughly half.

## step02b — cost model (2026-11-30)

**Prediction (written before running `scripts/cost_model.py`).**
- PQN trains at least 8x faster per env step than the DDQN baseline (155.8 steps/s), so > 1,246 steps/s.
- For every paper, the 3 baseline runs, not the method runs, set the largest affordable B: the batch
  that contains the baseline runs is the longest one in the makespan.
- What would count against it: PQN below 1,246 steps/s; or a paper whose method runs are slower
  than 155.8 steps/s, so that its method batches take longer than the baseline batch.

**Paper settings checked against docs/papers/ (corrections to the prompt's inputs).**
- PQN: as given. Table 5 (Atari): 128 envs x 32 steps, 2 epochs x 32 minibatches, so minibatch 128
  and 1 gradient step per 64 env steps. At 16 envs: 2 x 4 minibatches of 128 per 512.
- DRND: Table 6's **M = 128 is the number of environments**, not a minibatch size. In the authors'
  code (github.com/yk7333/DRND, commit e1ea983):
  - `online/config.conf`: NumStep 256, MiniBatch 4, Epoch 4;
  - `online/agents.py` `train_model` **re-runs all targets in every minibatch** (so a sample goes
    through the targets 1 + K = 5 times, not once), and does one Adam step on PPO + predictor loss;
  - the default `num_target=5` is never overridden, while the paper says N = 10. We use 10.
- Explore-Go: as given (Algorithm 1, App. H; K = 8 for a 20-step timeout, K = 200 for 525,
  App. F). The starter env has **no timeout** (step01b: 0 truncations), so K = 0.4 x p95 length
  (341) = 136.

**Observed** (`python scripts/cost_model.py`, CPU allocation 56786990; `results/smoke/cost_table.md`):

| run type | ms / env step | steps/s | x DDQN |
|---|---|---|---|
| DDQN baseline (measured) | 6.418 | 156 | 1.00 |
| PQN | 0.558 | 1,792 | 11.50 |
| DRND | 0.649 | 1,540 | 9.88 |
| Explore-Go, exploration counted in B | 5.332 | 188 | 1.20 |
| Explore-Go, not counted (paper) | 7.951 | 126 | 0.81 |

- Largest B (sweep) with makespan <= 0.7 H: PQN and DRND reach 5M at H = 24 h for every P, and
  10M at 48 h. Explore-Go reaches 1–2M at 24 h and 2–10M at 72 h.
- Baseline share of the makespan: PQN 74–92%, DRND 71–91%, Explore-Go 17–55%.

**Claims vs. reality.**
- "PQN >= 8x faster than DDQN": **holds**, 11.5x. It is an estimate built from measured parts, and
  it is mostly emulator time. If action selection costs a third of the bound used, it rises to
  about 13x.
- "The 3 baseline runs set the largest B for every paper": **holds for PQN and DRND, fails for
  Explore-Go.** Explore-Go keeps DDQN's one update per learning step, so its 12 runs are about as
  slow as (counted in B) or slower than (not counted) the baseline runs, and they dominate.

**Omar's decisions on step02b (2026-11-30).**
- DRND uses the paper's N = 10.
- The paper and B are chosen after the smoke tests. Provisional: B = 5M fits 24 h for PQN or DRND at P = 3.
- Explore-Go exploration steps **count in B** (handout: same step budget for every condition).

**Claims vs. reality (additions).**
- DRND, paper vs. authors' code: the paper (Table 6, App. E.4) uses N = 10 targets. The authors'
  online code (github.com/yk7333/DRND, commit e1ea983) defaults to `num_target=5` (`online/agents.py`
  l.32) and `train.py` never overrides it. That code also re-runs all targets in every minibatch of
  every epoch (`agents.py` l.102–110), which Algorithm 1 doesn't show. We follow the paper (N = 10)
  and cost the per-minibatch re-runs as in the code.
- Explore-Go §4 itself says that training only on post-exploration experience "does reduce the
  sample efficiency of Explore-Go". Counting exploration steps in B (our choice) makes that cost
  visible under the same step budget.

## step03a — PQN smoke test: code and tests (2026-11-30)

**Prediction (written before any code).** Without LayerNorm, |Q| grows larger and learning (max_x) is
worse than with LayerNorm, but training does not necessarily diverge: PQN Fig. 6a shows NoNorm still
learns in Atari-10. What would count against it: NoNorm reaching similar or higher max_x with similar
|Q|; or NoNorm diverging (|Q| or loss going to inf/NaN) within 1M steps.

**Decisions (Omar, 2026-11-30).**
- DECISION: 03a is split into 03a-1/2/3. SUPPORT: CLAUDE.md's ~200-line rule; ~550 lines proposed.
- DECISION: a 2-1 guard in all training envs, as a truncation (bootstrapped). SUPPORT: CLAUDE.md's
  held-out rule; `starter/train.py` stores only terminated/life_lost as done.
- DECISION: the PQN smoke uses reward_scale 1/15 (LN on/off x 2 seeds), plus scale 1.0 (LN on/off,
  seed 0). SUPPORT: the authors' config has `reward_clip: True` (`pqn_atari.yaml` l.22); step 01
  reward range -30..+12, +500 stage bonus; positive scaling preserves the greedy policy.
- NOTE (design-variation candidate, PQN): reward scaling instead of the paper's clipping, "because
  we observed rewards up to +500 vs the paper's [-1, 1]". SUPPORT: step 01.

**03a-1 done (learner only).** `src/pqn_net.py`, `src/pqn.py` (config, `lambda_returns`,
`epsilon`, `PQNAgent.select_actions/max_q/update`), `scripts/test_pqn.py` -> `PQN_TESTS_OK` on the
CPU allocation. The hand-computed λ-return test was first written with λ = 0.5 and missed a swapped
λ/(1−λ) mutation; it now uses λ = 0.8 and catches swapped λ, ignored truncation and ignored terminal.
Design choice: next_q_max comes from one batched forward over the *real* next observations, so the
2-1 truncation bootstraps from the right state. The authors reuse the acting Q-values, and treat
every `done` from envpool as terminal (`pqn_atari.py` l.289), so they need no real next obs.

**Decision (Omar, 2026-11-30): keep PyTorch default initialisation (as in the starter).**
Deviation from the authors' code: they use He-normal (`pqn_atari.py` l.44, 53, 62, 67). PQN
Algorithm 1 and §4 don't specify an init, and keeping the starter's makes LayerNorm the only network
difference from the baseline (the "LN off == starter online branch" test).

**LayerNorm prediction, update (appended; the original above stands).** At initialisation LN-on
already has larger |Q| (mean 0.36 vs 0.03) and gradient norm (5.0 vs 0.11) than LN-off (03a-1 test).
So the test is **growth and stability, not level**: max|Q|(t) / max|Q|(0) and the TD loss over time,
plus max_x. The prediction: LN-off's max|Q| ratio grows more, its TD loss is less stable, and its
max_x is lower; it need not diverge.

**03a-2 done (training loop, CPU tests only).**
- `src/pqn.py`: `collect_rollout` (16 envs x 32 steps by default), `transition_flags` (lost life =
  terminal; 2-1 truncation bootstrapped), `EpisodeLog` (per-episode CSV), `train_pqn` (per-update
  CSV, summary.json), `save_checkpoint` / `load_checkpoint`.
- `src/vec_env.py`: `HeldOutGuard`, in every env that `make_vec_env` builds.
- Guard check: the pretrained policy started at 1-4 never cleared it (3 tries: episodes ended at
  steps 126, 219, 123; best max_x 1202). So the guard is unit-tested with a fake env that switches
  from 1-4 to 2-1. The bootstrapped target for a truncation is covered by the λ-return hand test.
- 2,000-step runs on 4 envs (CPU, reward_scale 1/15), 16 updates each, all finite:

| LN | episodes | end causes | last TD loss | max\|Q\| ratio at the end | steps/s (CPU) |
|---|---|---|---|---|---|
| on | 16 | game_over, stall_kill | 0.6625 | 4.37 | 268 |
| off | 24 | game_over, stall_kill | 0.4865 | 30.36 | 290 |

  This is too short to test the prediction, but the ratio already moves in the predicted
  direction (30x vs 4x).

**Decisions (Omar, 2026-11-30, on 03a-2).**
- Keep bootstrapping a guard truncation from the first 2-1 frame. It is one target value (a forward
  pass), never a trained-on transition. Firing on `flag_get` in 1-4 relies on a signal the starter
  says can be skipped (StageTracker.update), and could cut off the +500 stage reward.
- Guard events per run go in summary.json (`guard_events`). **Any non-zero count in the final runs
  goes to Limitations.**
- Metric fix: the max|Q| ratio to the first update is misleading (LN-off starts at |Q| ~ 0.03, so
  30x is ~0.9). The primary stability measure is now **max|Q| in raw reward units** over env steps
  (`q_abs_max_raw` = max|Q| / reward_scale), against the bound r_max / (1 − γ) = 12 / 0.01 = **1,200**
  raw (80 after scaling by 1/15), in the column `q_bound_raw`. The +500 per stage cleared is outside
  this bound (≤ 4 stages before the guard, so ≤ +2,000). Derivation in `docs/walkthroughs/step03a-3.md`.

**03a-3: runs submitted (Omar's approval for exactly these two submissions, 2026-11-30).**
- CPU checks (cn509-07-l): `train_pqn.py --array-index 1 --total-env-steps 2000` → 2,048 steps,
  14 stall kills, 0 guard events, q_bound_raw 1200. `ddqn_ref.py --total-env-steps 2000` → 2,000
  steps, 5 stall kills + 3 game overs, same episodes.csv columns. That is below the starter's
  min_buffer_size of 5,000, so no learning: it checks the env, wrappers and logging only.
- After the `EpisodeLog` refactor, `test_pqn.py` gives exactly the 03a-2 numbers (TD loss 0.6625,
  16/24 episodes).
- `--test-only` accepted both scripts (start estimate 2026-12-02 13:33; these estimates have been
  pessimistic).
- **Submitted 2026-11-30 22:40:45 from cn509-07-l, code at commit fe66da5:**
  - **56790763**: `slurm/pqn_smoke.sbatch`, array 0–5, each 1 A100 + 16 CPUs, 64 GB, 20 min,
    1M env steps:

| task | run dir | LayerNorm | reward_scale | seed |
|---|---|---|---|---|
| 0 | runs/pqn_smoke/ln_on_rs15/0 | on | 1/15 | 0 |
| 1 | runs/pqn_smoke/ln_off_rs15/0 | off | 1/15 | 0 |
| 2 | runs/pqn_smoke/ln_on_rs15/1 | on | 1/15 | 1 |
| 3 | runs/pqn_smoke/ln_off_rs15/1 | off | 1/15 | 1 |
| 4 | runs/pqn_smoke/ln_on_rs1/0 | on | 1.0 | 0 |
| 5 | runs/pqn_smoke/ln_off_rs1/0 | off | 1.0 | 0 |

  - **56790764**: `slurm/ddqn_ref.sbatch`, 1 A100 + 4 CPUs, 32 GB, 3 h 45 min. Starter DDQN from
    scratch, 1M env steps, seed 0 → runs/ddqn_ref/0.
- Risk: the PQN walltime (20 min) is only 2x an *estimate*, and the extra Python per step
  (EpisodeLog, real_info) was not in the cost model. A run slower than 833 steps/s times out. The
  checkpoint every 250k steps is the fallback, but there is no resume yet.
- **Resubmission (Omar's decision: no resume code; longer walltime).** 2026-11-30 22:46: `scancel 56790763`
  (still pending, never ran). Resubmitted the same file and code (HEAD a90678f = fe66da5 code +
  docs) as `sbatch --time=00:45:00 slurm/pqn_smoke.sbatch` → **56791457**, array 0–5, same 6
  tasks. The file still says 20 min; the command-line flag overrides it. 56790764 (DDQN) unchanged.
  While these jobs are pending, the code they run (src/pqn.py, src/pqn_net.py, src/vec_env.py,
  src/runinfo.py, scripts/train_pqn.py, scripts/ddqn_ref.py) is not edited, because jobs run from
  the working tree.

## step05 — Explore-Go smoke test: start-state diversity and budget cost, CPU only (2026-11-30)

**Prediction (written before reading the appendices or writing code).** Given step 01 (random play
in 1-1: median max_x 597), right-biased random exploration with K >= 136 spreads start states over a
large part of 1-1. But the stall kill ends a sizeable share of exploration phases early, so 20–40%
of all env steps go to the phase (exploration + discarded resets). What would count against it:
start x for K >= 136 concentrated near the start like k = 0, or a phase share outside 20–40%.
- **Accept A100 or V100 (Omar's decision, 2026-11-30 ~22:55; jobs still pending).**
  `sbatch --test-only` probes (no jobs created):

| script | --constraint | --cpus-per-task | result |
|---|---|---|---|
| pqn_smoke | a100\|v100 | 12 | accepted |
| pqn_smoke | v100 | 12 | accepted, with warning "requested number of CPUs per GPU is 6 or less" (soft cap) |
| pqn_smoke | a100\|v100 | 8 | accepted |
| pqn_smoke | v100 | 8 | accepted, same warning |
| ddqn_ref | a100\|v100 / v100 | 4 | accepted |

  Chosen: PQN `--constraint="a100|v100" --cpus-per-task=12 --time=00:45:00`; DDQN
  `--constraint="a100|v100"`, 4 CPUs, 3:45:00, otherwise as before.
  - **The budget is counted in env steps, so the GPU type affects only wall-clock time.**
    `num_envs` is fixed at 16 for all conditions: it is an algorithm setting, not a hardware one.
    With 12 CPUs, 16 env workers share 12 cores, so steps/s will be lower than at 16 CPUs.
  - Each task's GPU is in its .out file (the `nvidia-smi --query-gpu=name` line) and in the
    `sacct` node list.
- **Resubmitted 2026-11-30 22:58:55** (approved): **56792596** = `pqn_smoke.sbatch` array 0–5 with
  `--constraint="a100|v100" --cpus-per-task=12 --time=00:45:00`; **56792597** = `ddqn_ref.sbatch`
  with `--constraint="a100|v100"`. Code commit cd0a000 (same code as fe66da5). GPU type per task:
  to be read from the .out files when they run.
- **Mistake: I cancelled a running task.** 56791457_0 had started at 22:54:14 (A100, gpu110-16,
  16 CPUs). The `squeue` I ran just before `scancel` showed it as R, and I cancelled anyway, at
  22:58:53 after 4 min 39 s. Its partial logs (205k env steps, 401 updates, 1,713 episodes) were
  moved to `runs/pqn_smoke_cancelled/` so the new task 0 doesn't overwrite them. They are not a
  result, only a speed measurement.
- **Claims vs. reality (step 02b cost model): PQN runs at ~760 env steps/s, not 1,792.** The
  partial run: 921 steps/s while ε was high, settling at 747–770 (A100-SXM4-80GB, 16 CPUs,
  16 envs). The model missed per-step Python costs: action selection with a GPU→CPU copy every
  vector step, `real_info`/`StageTracker` bookkeeping, the extra bootstrap forward pass, and
  CPU-side rollout stacking. At 760 steps/s, 1M steps take ~22 min, so the original 20-min
  walltime would have timed out. PQN is ~4.9x DDQN per env step, not 11.5x. The step02b affordable-B
  table is therefore too optimistic for PQN; re-run it with the measured rate once the smoke runs
  finish.

**step05 observed** (`scripts/bench_explore_go.py`, CPU allocation 56786990, 500 starts per config,
12 min 54 s; `results/smoke/explore_go.md`, `explore_go_start_x.png`):
- k = 0: all starts at x = 40. K = 136, right-biased: start x p25 / p50 / p95 = 186 / 340 / 722;
  uniform 126 / 274 / 594. Everything stays in 1-1; starts pile up at ~580–600 and almost never pass ~760.
- Phase share of env steps (untrained agent): K = 50: 12.5% / 14.9%; K = 136: 36.4% / 38.6%;
  K = 300: 64.3% / 66.2% (uniform / right-biased).
- Discarded phases at K = 136: 27.5% / 34.3% of attempts, mostly lost lives (156 / 186), not stall kills (34 / 75).

**Claims vs. reality (step05).**
- "Spreads start states over a large part of 1-1": **partly wrong.** The spread is real (40 → ~720,
  versus a single point at k = 0), but it covers only the stretch a random walk reaches (~0–760). The
  right bias and K = 300 don't push it further.
- "20–40% of env steps go to the phase" at K >= 136: **holds at K = 136** (36–39%), **fails at
  K = 300** (64–66%). The mechanism was wrong: discards come mostly from **lost lives**, not stall kills.
- Paper check: "K ≈ 0.4 x episode limit" is approximate. The paper uses 8/20 (0.40, F.1), 50/100
  (0.50, Four Rooms Table 5) and 200/525 (0.38, F.3).
- GPU types so far (from the .out files): **56792597 (DDQN ref): Tesla V100-SXM2-32GB, gpu211-10**,
  started 22:59:45. **56792596_0: Tesla V100-SXM2-32GB, gpu214-18**, started 22:59:45. Tasks 1–5
  pending at 23:02.

**Decisions (Omar, on step05).**
- Timed-out PQN tasks are not resubmitted unless necessary. The smoke analysis compares all runs up
  to the largest env-step count that every run reached. Resubmit (A100|V100, `--time=01:30:00`) only
  if that common count is below 500k.
- New CLAUDE.md compute rule (after my mistake with 56791457_0): never `scancel` a job that `squeue`
  shows as running (R) without asking Omar first.
- PQN measured ~760 env steps/s (A100, 16 CPUs, partial run 56791457_0) vs 1,792 modelled in step 02b.
  **S6 will recompute the cost table from measured speeds.**

## step04 — DRND smoke test, Part A: does the bonus track visit counts? (2026-11-30)

**Prediction (written before reading the appendices or writing code).** The bonus decreases with the
visit count n for both DRND and RND. DRND's b2 tracks 1/sqrt(n) only for bins with large n. DRND's
correlation with n is at most modestly stronger than RND's. What would count against it: a bonus
that does not fall with n; b2 following 1/sqrt(n) across all n; or DRND's Spearman correlation far
above RND's (or below it).

**PQN smoke runs finished (56792596, all tasks on Tesla V100-SXM2-32GB, 12 CPUs; analysis is 03b).**
All 6 tasks COMPLETED in 12–16 min, each at 1,000,448 env steps, with **0 guard events** and no
tracebacks. GPU nodes: gpu214-18, gpu210-10, gpu210-06 (x2), gpu208-14, gpu210-14. steps/s for
tasks 0–5: 1,104 / 1,402 / 1,327 / 1,375 / 1,378 / 1,085.
- **Correction to my earlier "~760 steps/s" claim.** That number came from one partial run on an A100
  node (AMD EPYC 7713P, 16 CPUs). The V100 nodes (Intel, 12 CPUs) ran PQN 1.4–1.8x faster. PQN's
  speed depends on the node's CPU, not on the GPU. Measured range so far: 760–1,402 steps/s vs 1,792
  modelled. S6 should use the per-node measurements.

**step04 observed** (`scripts/bench_drnd.py`, CPU, 12 min 19 s; `results/smoke/drnd_bonus.md`):
- Stream: 100k steps of pretrained + ε = 0.1 over 1-1..1-3; 111 bins (stage, x // 64); n from 1 to
  2,332.
- Spearman(bonus, n) at 10k / 25k / 50k / 100k:
  - DRND b: −0.35 / −0.37 / −0.45 / −0.47;
  - DRND b2: −0.16 / −0.06 / −0.11 / −0.13;
  - RND b: −0.37 / −0.41 / −0.50 / −0.51.
- Log-log slope of b2 vs n at 100k: −0.02 (n ≥ 100), against −0.5 predicted by Lemma 4.3. b2 is nearly
  constant (~100–135 of 512).
- Normalised bonus per step (the authors' scaling): DRND mean 0.019, RND 0.011. Extrinsic reward in
  the stream: mean +10.5, std 20.1.

**Claims vs. reality (step04).**
- "The bonus decreases with n for both": **holds, moderately** (ρ ≈ −0.35 to −0.51, large scatter).
- "DRND's b2 tracks 1/sqrt(n) only for bins with large n": **fails.** b2 doesn't track n at all,
  even for n ≥ 100 (slope −0.02). Lemma 4.3 needs exact repeated states (Eq. 4); Mario frames in a
  bin differ, and the predictor generalises.
- "DRND's correlation with n is at most modestly stronger than RND's": **fails in direction.** RND's
  is slightly stronger at every checkpoint (by 0.02–0.05). The paper's §5.1 result (one-hot toy
  data) does not carry over to this test.
- With the authors' coefficients, the bonus is ~1–2% of a clipped extrinsic step and ~0.2% of our
  unclipped one: exploration bonuses would barely move the learning signal unless the intrinsic
  coefficient is raised.

**Decision (Omar, on step04): no DRND Part B.** Part A failed both preconditions:
- b2 carries no count signal (slope −0.02 vs −0.5);
- RND ≥ DRND in rank correlation at every checkpoint;
- the bonus is ~0.02 per step vs ~10.5 extrinsic.

**Conclusion: no evidence of DRND's mechanism in Mario at smoke-test scale (1 seed, 100k steps,
64-px bins).** Explanation: Lemma 4.3's estimator y(x) = (f*² − μ²)/(B2 − μ²) ≈ 1/n relies on Eq. 4,
f*(x) = (1/n) Σ c_i(x): the optimal predictor is the average of the targets drawn on the n visits
of *exactly the same* x. That holds for exact repeats (the paper's one-hot toy data, §5.1). On Mario
frames, states rarely repeat exactly, a bin holds many distinct frames, and the predictor
generalises across similar screens. So f_θ − μ reflects fitting error on a type of screen, not the
visit count of one state.

## step03b — analysis of the PQN smoke runs (2026-11-30)

**Pre-registered criterion (written before making any plot).** LayerNorm on vs off differ
"visibly" if
- (i) LN-off max|Q| (raw units) exceeds the 1,200 bound, or its TD loss grows without settling; OR
- (ii) the gap in max_x between conditions exceeds the gap between the two seeds of one condition.

Data: 56792596 tasks 0–5 (1,000,448 env steps each, V100). The DDQN reference 56792597 was still
running when this was written; it is compared up to the steps it has reached.

**step03b observed** (`scripts/analyse_pqn_smoke.py`, CPU, ~1 min; `results/smoke/pqn_smoke.md`; DDQN
at 398,561 steps).
- max|Q| raw ≤ ~720 in every run (bound 1,200). The TD loss in raw units is noisy (10¹–10³) without
  a trend.
- Gradient norm: ~10³–10⁴ at reward scale 1.0 (every update clipped at 10), ~10–100 at 1/15.
- Mean max_x over the last 100k, scale 1/15: LN-on 1,668 / 810; LN-off 1,436 / 1,076. Scale 1.0:
  LN-on 1,045, LN-off 699.
- 1-1 clears: PQN 1 in total (LN-off seed 0, at 984k). DDQN: first at 152k, 79% of episodes in
  its last 100k (to 399k).
- Greedy, from 1-1 with the guard on: no PQN final checkpoint clears 1-1 (max_x 722–1,790); the
  DDQN 250k snapshot clears 1-1 (ends in 1-2).

**Claims vs. reality (step03a prediction and step03b criterion).**
- "Without LN, |Q| grows larger and learning (max_x) is worse, but no certain divergence":
  - no divergence: **holds**;
  - larger |Q| growth without LN: **not seen** (all runs ≤ ~720, LN-off not above LN-on);
  - worse max_x without LN: **not separable** (condition gap 16 vs seed gaps 360 and 858).
- Pre-registered criterion: **neither (i) nor (ii) is met.** LN on vs off do not differ visibly at
  1M steps with 2 seeds.
- Unplanned finding: PQN at its Table-5 settings learns far less per env step than the starter
  DDQN (1 vs ~79% of episodes clearing 1-1). Likely factors, untested: 16x fewer gradient samples
  per env step, γ 0.99 vs 0.9, ε 0.001 after 100k.

## step06a — overnight decision runs (2026-12-01)

**Decision (Omar, on step03b):** test the 03b hypotheses tonight, one variable at a time, before
choosing the paper. In parallel, give Explore-Go its fair test (its central claim, generalisation,
is untested so far).

**Part A, PQN data-reuse diagnostic.** Base = the smoke config (LN on, reward_scale 1/15, Table-5
schedule). One change per variant, 2 seeds each, 1M env steps:
- v1 `reuse`: NUM_EPOCHS 2 → 8 (each transition used 8x instead of 2x; minibatch 128 unchanged);
- v2 `gamma`: γ 0.99 → 0.9 (the starter's value);
- v3 `eps`: ε linear 1.0 → 0.05 over the first 300k steps (the starter's 0.99999^step reaches 0.05
  at ~300k), instead of 1.0 → 0.001 over 100k.

**Prediction (before any code or result):** v1 closes most of the gap to DDQN (its first 1-1 clear
comes well before 1M); v2 and v3 help less. What would count against it: v1 no better than the smoke
runs (no 1-1 clears), or v2/v3 clearly better than v1.

**Part B, Explore-Go generalisation test. Fixed before any result:**
- **Validation stage V = 3-1.** Rule: the first stage of world 3. It is unreachable in training,
  because the 2-1 guard ends every episode that enters world 2. It is **not** the held-out 2-1, which
  stays untouched.
- Runs: DDQN + Explore-Go (uniform random exploration, as in the paper's F.1 / App. C; K = 136),
  seeds {0, 1}; plain DDQN seed 1. Plain DDQN seed 0 is the running reference 56792597. Each run has
  1M **counted** env steps (agent + exploration-phase steps).
- Evaluation: per final checkpoint, 20 episodes on 3-1 with `make_env(start='3-1', one_stage=True,
  shaped=False)` at ε = 0.05 (the env is deterministic, so a greedy policy gives one repeated
  episode); the same on 1-1. Mean and spread of max_x and completion, per seed.

**Prediction (before any code or result):** DDQN + Explore-Go scores a higher max_x on 3-1 than DDQN
at equal counted steps, but by less than the gap between seeds, i.e. no clear effect at 1M steps
with 2 seeds. What would count against it: an Explore-Go advantage larger than the seed gap (a clear
effect), or Explore-Go below DDQN on 3-1.

Measured DDQN speed for the walltime: the reference 56792597 is at 570,602 steps after 71.9 min on a
V100 = 132 steps/s, so 1M takes ~126 min. With 2x margin, the DDQN-family runs get 4 h 30 min.

**step06a: CPU checks (cn509-07-l) and submissions.**
- `train_pqn.py --grid diag --array-index 0 --total-env-steps 2000` → 2,048 steps, config
  num_epochs 8, γ 0.99. The smoke-grid mapping is unchanged (printed for all 6 indices).
- `ddqn_explore_go.py --budget 2000` → stopped at **2,002 counted steps** (839 agent + 1,163
  exploration; 6 phases discarded for life_lost), `final.pt` saved, and episodes.csv logs counted
  steps.
  - Seen: an agent episode lasting 3 steps. The shaped env's stall counter keeps running through the
    exploration phase, so a phase that ends stalled leaves the agent little time. This is how
    Explore-Go behaves on Mario, not a bug.
- `ddqn_ref.py --seed 1 --total-env-steps 2000` → fine. The `LoggedEpisodes` change logs counted steps
  only when the wrapped env has `counted()`, so plain DDQN logs agent steps as before.
- `eval_validation.evaluate` on the test checkpoint, 2 episodes per stage → it works.
  `make_env(start='3-1')` starts at world 3, stage 1, x = 40.
- **Submitted 2026-12-01 00:14:57 from cn509-07-l, code at d80088e (Omar's approval for exactly
  these):**
  - **56801439** `pqn_diag.sbatch`, array 0–5, A100|V100, 12 CPUs, 45 min → `runs/pqn_diag/<variant>/<seed>`:
    0/1 = v1_reuse seeds 0/1; 2/3 = v2_gamma seeds 0/1; 4/5 = v3_eps seeds 0/1.
  - **56801440** `ddqn_family.sbatch`, array 0–2, A100|V100, 4 CPUs, 4 h 30 min:
    0 = DDQN + Explore-Go seed 0; 1 = DDQN + Explore-Go seed 1 → `runs/ddqn_explore_go/<seed>`;
    2 = plain DDQN seed 1 → `runs/ddqn_ref/1`.
  - **56801441** `eval_validation.sbatch` (CPU, batch, 1 h), `--dependency=afterok:56792597:56801440`
    → `results/smoke/eval_validation.json`.
- Still to do when 56792597 finishes: `source scripts/env.sh && python scripts/analyse_pqn_smoke.py`
  (~1 min, CPU).

## step06b — analysis of the overnight runs and smoke-test summary (2026-12-01)

**Answer to the step-06a question (Omar):** if the eval job is stuck because a dependency failed,
scancel it and run eval_validation.py by hand on the checkpoints that exist; name any missing seed.
(Not needed: all of 56792597, 56801439, 56801440 and 56801441 ended COMPLETED, exit 0.)

**Pre-registered criteria (copied here before any analysis was run; Omar, step06b prompt):**
- A PQN variant **"closes the gap"** to DDQN if, in BOTH seeds, its first 1-1 clear comes before
  500k env steps AND its 1-1 clear share over env steps 300k–400k is at least half of the DDQN
  reference's share over the same window.
- Explore-Go shows a **"generalisation effect"** on V = 3-1 if the LOWER of the two DDQN+EG seeds'
  mean max_x on 3-1 exceeds the HIGHER of the two plain-DDQN seeds'. Otherwise "not separable at 2 seeds".

Implementation choices fixed with the criteria (before the numbers):
- "1-1 clear" = an episode with `stages_cleared >= 1` in episodes.csv; "first clear" = the env_steps
  value logged when that episode ended. Episodes are assigned to a window by the env_steps at their end.
- "DDQN reference's share" = the share for each plain-DDQN seed (0 and 1); the PQN variant has to
  reach half of the share of **each** of them to pass (the stricter reading). If the two readings
  disagree, the report says so.
- Explore-Go: env steps in episodes.csv are counted steps (agent + exploration), the same budget axis.

**step06b results (analysed on cn509-07-l; criteria above were committed first, ed76d3e).**
- All jobs COMPLETED; all 16 training runs analysed (6 smoke, 6 diag, 4 DDQN-family) ran on
  V100-SXM2-32GB; 0 guard events anywhere.
- `analyse_pqn_smoke.py` re-run with the finished DDQN reference: DDQN seed 0 clears 1-1 in 0.806
  of its last-100k episodes, first clear at 151,894 steps; its greedy final.pt clears 1-1.
- **PQN criterion: no variant closes the gap** (both readings). No PQN run clears 1-1 in
  300k–400k (DDQN: 0.792 / 0.776). First clears: v1 545k/592k, v2 901k/771k, v3 671k/160k, base never.
  End-of-run clear share (last 100k): v1 0.22/0.22, v2 0.16/0.002, v3 0.30/0.44, base 0/0.
  **Prediction wrong:** v1 did not close most of the gap, and v3 was at least as good as v1.
- **Explore-Go criterion: "not separable at 2 seeds".** 3-1 mean max_x: EG 481.6 / 450.9, DDQN
  660.6 / 525.5; the direction is against the prediction (EG lower). No checkpoint completes 3-1.
  1-1 completion: EG 0.50 / 0.30, DDQN 0.30 / 0.60.
- Stall-counter artifact: 1.47% / 2.18% of DDQN+EG agent episodes are stall-killed within 15 agent
  steps (plain DDQN 0.04%). Phase share of the counted budget: 18.3% / 18.4%.
- Measured speeds (V100): DDQN 131/128, DDQN+EG 132/128 (no speed-up from the phase, modelled 1.2x),
  PQN 2-epoch 1,085–1,402, PQN 8-epoch 606/986 steps/s. Recomputed B* at P=6, H=48 (slowest run of
  each kind): PQN 11.97M, DRND 11.61M (estimate), Explore-Go 4.93M. Full table: results/smoke/SUMMARY.md.
- Plot fix: windows with < 5 episodes are no longer plotted (the last 20k window held only the few
  episodes logged past 1M and showed a spurious spike to 1.0 clear share).

## step07 — PQN pre-flight ("pqn_mario") and a smoke-model package for teammates (2026-12-01)

**Paper status:** the group has NOT chosen yet. **PQN is the coach's recommendation for discussion
(recommended, pending group decision).** Step 07 runs anyway: its results are part of the evidence.

**Config "pqn_mario"** = PQN Table 5 at 16 envs (as in 03a), except:
- reward_scale 1/15;
- NUM_EPOCHS 8 (v1);
- ε linear 1.0 → 0.05 over the first 300k env steps, **absolute**, so it stays 300k when B changes
  (v3; in 06a it was a fraction of the run).

Runs: 4 tasks, LayerNorm on/off × seeds 0 and 1, 1M env steps each.

**Pre-registered criteria (Omar, step07 prompt; written before any code or run):**
- **Pre-flight passes** if LN-on clears 1-1 before 400k env steps in BOTH seeds AND has a 1-1 clear
  share ≥ 0.5 over the last 100k env steps of each seed. Definitions as in 06b: first clear = env
  steps logged at the end of the first episode with stages_cleared ≥ 1; share = fraction of episodes
  ending in the window that cleared 1-1.
- **LN on vs off** is judged with the 03b criterion. They differ "visibly" if
  - (i) LN-off max|Q| (raw) exceeds the 1,200 bound, or its TD loss grows without settling; OR
  - (ii) the max_x gap between conditions (mean over seeds, last 100k) exceeds the gap between the
    two seeds of one condition.

**Prediction (before any run).**
- Combining v1 and v3 helps more than either alone: LN-on's first clear comes at ~250–450k, and the
  last-100k clear share is 0.4–0.6. The pre-flight is a near miss or a narrow pass: at least one of
  its four conditions is close to its threshold.
- LN on vs off is again not visibly different (no divergence in 1M steps).
- What would count against it:
  - no clear before 500k in either LN-on seed (the combination does not add up);
  - a clear share above 0.7 (much better than predicted);
  - LN-off diverging (|Q| above 1,200).

**step07 (a): checks and submission.**
- `python scripts/test_pqn.py` → PQN_TESTS_OK. New check: absolute ε at 0/150/300/9,000 steps →
  1.0 / 0.525 / 0.05 / 0.05 with total_steps 10,000.
- `train_pqn.py --grid mario --print-grid` → 0 ln_on s0, 1 ln_on s1, 2 ln_off s0, 3 ln_off s1.
  The smoke and diag grids are unchanged.
- CPU, 2,000 steps, tasks 0 and 3 → 2,048 steps each. Config as intended (num_epochs 8, eps_finish
  0.05, eps_decay_steps 300,000, scale 1/15, LN on/off). Logged ε at 2,048 = 0.99351 (expected
  1 − 0.95 × 2048/300k).
- **Submitted 56818353** `slurm/pqn_mario.sbatch` (array 0–3, A100|V100, 12 CPUs, 55 min) at
  2026-12-01T03:50 from cn509-07-l, code 9514edc → `runs/pqn_mario/ln_{on,off}/{0,1}`.
  - All 4 tasks landed on V100.
  - Task 0 was at 675k steps after 10 min (1,112 steps/s); ε stays at 0.05 after 300k.

**step07 (b): submission/agent.py and share/smoke_models/.**
- `submission/agent.py` rebuilds the Q-network with `pqn_net.build_pqn_net`.
  - `use_layernorm` is read from the checkpoint; it defaults to False for starter DDQN checkpoints,
    which have the same parameter names.
  - So one file loads both kinds of checkpoint.
- Q-values equal the original loaders' on 64 random inputs: max |ΔQ| = 0.0 for all four models.
- `verify.py`, run from a fresh copy of starter/ with agent.py + pqn_net.py and PYTHONPATH unset:

  | model | stages cleared | score |
  |---|---|---|
  | ddqn_scratch_s1 | 1 | 18,800 |
  | ddqn_explorego_s0 | 2 | 42,250 |
  | pqn_explore_s1 | 1 | 18,800 |
  | pqn_reuse_s0 | 1 | 19,850 |

  The starter's own agent.py gives identical results on the two DDQN models. No game reached 2-1
  (≤ 2 stages cleared).
- Package: `share/smoke_models.zip`, 21,159,644 bytes. Only README.md is tracked; the checksums
  were re-checked from the extracted zip (all OK).

## step07b — pre-flight verdicts and a gradient-clipping stress test (2026-12-01)

**New rule (Omar, step07b):** verify.py results are reported once, at the end, and are never used to
choose settings. verify.py plays on into the held-out 2-1 when a model clears 4 stages.

**Stress test: rationale (Omar, step07b).**
- PQN Table 5 uses MAX_GRAD_NORM 10. In 03b the pre-clip gradient norms were ~10–100 at reward scale
  1/15, so clipping acts on almost every update.
- Clipping bounds each step, so it may be doing LayerNorm's job. PQN's Theorem 2 analyses
  *unclipped* TD updates.
- So "LN-off did not diverge" (03b) may say more about clipping than about LayerNorm.

**Stress config:**
- "stress" = pqn_mario with clipping OFF (max_grad_norm = None; the pre-clip norm is still logged).
- 4 tasks: LN on/off × seeds 0, 1; 1M env steps each.
- A task whose values become non-finite stops cleanly and logs it. That is a result, not a crash.

**Pre-registered criterion (written and committed before any code; I have not opened any pqn_mario
result yet):**
- **"Instability without LN"** if, with clipping OFF:
  - LN-off exceeds the 1,200 raw |Q| bound, or produces non-finite values, in ≥ 1 seed; AND
  - LN-on stays below the bound in both seeds.
- Otherwise: **"no instability without LN or clipping"**.
- Definitions fixed now:
  - "exceeds the bound" = any logged update over the whole run has q_abs_max_raw > 1,200 (a
    minibatch max |Q| in raw reward units, as in 03b);
  - "non-finite" = the training loop's stop (a NaN or inf in the TD loss, the gradient norm or Q).
- Known caveat: 1,200 = r_max/(1−γ) without stage bonuses. A run that clears 1-1 often could
  legitimately approach it (+500 per clear; 3,200 with 4 bonuses). The criterion is applied as
  written; the 3,200 line is reported as context.

**Prediction (before any run).**
- LN-off without clipping still does not diverge: |Q| stays below 1,200 in both seeds, because the
  1/15 reward scale keeps targets small. So the verdict will be "no instability without LN or
  clipping".
- Pre-clip gradient norms will be larger than in 03b, and learning may be noisier.
- What would count against it: any LN-off seed above 1,200 or non-finite.

**step07b (a): pre-flight results (job 56818353; all 4 tasks COMPLETED on V100 in 14–16 min,
1,080–1,170 steps/s; 0 guard events).** Analysed with `scripts/analyse_preflight.py`, which uses the
06b tools on the same axes as DDQN seeds 0/1 and v1/v3.

| run | first 1-1 clear | clear share, last 100k | max \|Q\| raw (whole run) | TD loss raw, last 100k | median grad norm |
|---|---|---|---|---|---|
| mario LN-on s0 / s1 | 419,264 / 322,688 | 0.690 / 0.682 | 1,104.8 / 1,046.1 | 598.8 / 566.6 | 15.4 / 15.4 |
| mario LN-off s0 / s1 | 490,640 / 592,640 | 0.479 / 0.419 | **1,241.1** / 1,111.5 | 902.0 / 976.6 | 33.5 / 31.6 |
| DDQN s0 / s1 | 151,894 / 105,424 | 0.806 / 0.783 | — | — | — |

- **Pre-flight verdict: FAILS narrowly.**
  - The share condition passes in both seeds (0.690, 0.682 ≥ 0.5).
  - The first-clear condition fails in seed 0: 419,264, against the 400k limit. Seed 1 passes at
    322,688.
- **LN on vs off (03b criterion): "visible" — both (i) and (ii) hold as written.**
  - (i) LN-off seed 0 exceeds 1,200 at exactly **one** update of 1,954 (1,241 at 602,624 steps).
    Over the last 100k it is 1,099, so (i) is fragile.
  - (ii) The max_x gap between conditions is 237, against seed gaps of 22 (on) and 89 (off).
- **Direction, stated plainly.** LN-off has the *higher* last-100k mean max_x (1,291/1,380 vs
  1,110/1,088). That is the 03b max_x caveat: LN-on clears 1-1 more often, and a clearing episode
  reports x in 1-2. On every learning measure LN-on is better:
  - clear share 0.69/0.68 vs 0.48/0.42;
  - earlier first clears;
  - half the pre-clip gradient norm;
  - ~35% lower TD loss.
- **Prediction (777f8da):**
  - "near miss or narrow pass": right, a near miss.
  - LN-on first clear ~250–450k: right (419k, 323k).
  - Share 0.4–0.6: LN-on was higher (0.69, 0.68), though not above 0.7.
  - "LN on vs off not visibly different": **wrong**.
- Combined (8 epochs + slow ε), LN-on reaches a DDQN-like clear share (~0.7–0.8 per 20k window) by
  ~900k steps (`pqn_preflight_max_x_vs_ddqn.png`). It is still ~200–300k steps later than DDQN to its
  first clear.

**step07b (b): clipping stress test results.**
- Job 56819624, all 4 tasks COMPLETED: tasks 0–2 on A100-SXM4-80GB, task 3 on V100; 14–20 min;
  834–1,234 steps/s.
- No task went non-finite; 0 guard events.

| LayerNorm | clipping | max \|Q\| raw (whole run) | TD loss raw, last 100k | first 1-1 clear | clear share, last 100k | median grad norm (max) |
|---|---|---|---|---|---|---|
| on | on (10) | 1,104.8 / 1,046.1 | 598.8 / 566.6 | 419,264 / 322,688 | 0.690 / 0.682 | 15.4 / 15.4 (80 / 62) |
| off | on (10) | 1,241.1 / 1,111.5 | 902.0 / 976.6 | 490,640 / 592,640 | 0.479 / 0.419 | 33.5 / 31.6 (368 / 244) |
| on | off | 1,113.3 / 1,020.8 | 465.9 / 584.6 | 241,376 / 118,720 | 0.769 / 0.625 | 12.6 / 12.2 (51 / 37) |
| off | off | 1,084.5 / 1,106.6 | 835.2 / 888.5 | 412,992 / 122,752 | 0.516 / 0.270 | 30.3 / 25.1 (292 / 174) |

(Cells are seed 0 / seed 1.)

- **Stress verdict (dfc2a69): "no instability without LN or clipping".**
  - LN-off without clipping stays below 1,200 in both seeds (1,085, 1,107) and stays finite.
  - LN-on without clipping also stays below the bound (1,113, 1,021).
  - The prediction was right.
- 03b criterion with clipping off: **not visible**. (i) is false; for (ii), the condition gap of 187
  is below LN-off's seed gap of 386.
- **Clipping is not doing LayerNorm's job here.**
  - Removing it changes neither stability nor learning visibly.
  - Unclipped pre-clip norms are about the same as clipped ones (median 12–30).
- **First clears are single episodes.** Every run has 0–3 1-1 clears before 400k. Sustained clearing
  starts at ~500–600k in all eight runs. So the early no-clip first clears (119k, 123k) are isolated
  episodes at high ε, not earlier learning. Equally, the pre-flight's seed-0 failure (419k vs 400k)
  turns on one episode.
- **Clear share per 100k, 600–700k:**

  | | LN-on | LN-off |
  |---|---|---|
  | clipped | 0.38 / 0.44 | 0.13 / 0.01 |
  | unclipped | 0.42 / 0.12 | 0.08 / 0.02 |

  LN-on is ahead of LN-off in both clipping settings, but with 2 seeds the seed spread overlaps
  (unclipped LN-on seed 1 is 0.12).

## step07c — final-candidate runs at 5M: pre-registration (2026-12-01)

**Omar's answers to step07b (logged as given).**
1. Pre-flight **failed as written**: seed 0's first clear was 419,264 > 400k, a single-episode statistic.
   It **passed on share** (0.690, 0.682 ≥ 0.5). We adopt pqn_mario as the method config, recorded
   as a narrow miss.
2. **Post-hoc observation.** Pooled over clipping (which showed no effect), all 4 LN-on runs have a
   higher last-100k clear share than all 4 LN-off runs (0.625–0.769 vs 0.270–0.516). One-sided
   permutation p = 1/C(8,4) = 1/70 ≈ 0.014. This is **suggestive only**: the metric was chosen after
   seeing the results. The final ablation pre-registers clear share (below).
3. The |Q| bound must include stage bonuses: 1,200 + 500 × (stages reachable before the 2-1 guard).
   From 1-1 that is 1-1…1-4, so 1,200 + 4 × 500 = 3,200 raw (already plotted as `BOUND_STAGES`).
4. Training-level max_x is not comparable between runs that clear stages, because it restarts per
   stage. **Primary training metrics from now on:** 1-1 clear share per 100k window, and stages
   cleared per episode.
- **Rule from now on:** criteria use window shares, never "first clear".

**Budget independence, checked before using 250k snapshots as shorter budgets.** A run cut at step
b equals a run of budget b if nothing in training reads the total budget.
- **Starter DDQN.** `DDQNAgent.epsilon(step)` = max(0.05, eps_start × 0.99999^step), with
  eps_decay = 0.99999 from `train.CONFIG` and eps_start = 1.0 set by `ddqn_ref.py`. There is no
  total-steps term; the floor is reached at step 299,572.
  - Adam has a fixed lr of 2.5e-4 and no scheduler (`starter/ddqn.py` l.317).
  - `train.TOTAL_STEPS` is only the loop bound. EVAL_EVERY = budget + 1 means no evaluation in
    either case.
- **pqn_mario.** `epsilon` uses `eps_decay_steps = 300,000`, so the fallback `eps_decay × total_steps`
  is never read.
  - Adam has a fixed lr of 2.5e-4 and no scheduler (`src/pqn.py` l.90).
  - `total_steps` is only the loop bound.
- **Logged configs agree:** all pqn_mario/pqn_stress summary.json files have lr 0.00025 and
  eps_decay_steps 300000; all ddqn_ref/ddqn_explore_go files have eps_decay 0.99999.
- **Test:** `test_budget_independence` (scripts/test_pqn.py) checks that:
  - PQN ε is identical at budgets 1M and 5M;
  - the lr is unchanged after updates;
  - the DDQN ε floor starts at 299,572.

**Runs (from scratch; labelled for the case "group chooses PQN and B ≤ 5M").**

| role | experiment | config | seeds | budget | snapshots |
|---|---|---|---|---|---|
| baseline | `runs/cand5m_ddqn/<seed>` | starter train_agent unchanged (`ddqn_ref.py`), eps_start 1.0, guarded + logged env, starter evaluation off | 0, 1, 2 | 5M env steps | save_policy every 250k |
| method | `runs/cand5m_pqn/ln_on/<seed>` | pqn_mario, max_grad_norm 10 (Table 5), LayerNorm on | 0, 1, 2 | 5M env steps | every 250k |
| ablation | `runs/cand5m_pqn/ln_off/<seed>` | pqn_mario, max_grad_norm 10, LayerNorm off | 0, 1, 2 | 5M env steps | every 250k |

- No evaluation on 2-1 inside training. The 2-1 guard is on in all runs.
- The snapshots are for held-out evaluation curves later. Nothing is evaluated or tuned on 2-1 now.

**[SUPERSEDED BEFORE RESULTS by step07c-amend below; kept as written.]**
**Pre-registered criterion for the final ablation (Omar, step07c; committed before submission).**
- **Primary metric:** 1-1 clear share per 100k window. That is, the fraction of training episodes
  ending in the window whose `stages_cleared ≥ 1`. Windows are [0,100k), [100k,200k), … of env steps
  at episode end.
- **Per run:** m = mean of the five 100k-window shares over the last 500k env steps
  ([4.5M, 5M)).
- **Verdict "LN-on > LN-off"** if both hold:
  - (a) m(LN-on, seed s) > m(LN-off, seed s) for all three seed pairs s = 0, 1, 2; AND
  - (b) mean over seeds of m(LN-on) − mean over seeds of m(LN-off) > max(spread_on, spread_off),
    where spread = max − min of the three m values within a condition.
- **Otherwise:** "LN-on not shown better than LN-off".
- Stages cleared per episode is reported alongside as the second training metric (no criterion).

**Prediction (mine, before submission).**
- At 1M, LN-on led by ~0.24 in clear share. By 4.5–5M, I expect both conditions to approach a
  ceiling on 1-1 (the plain DDQN seeds were already at ~0.8 by 1M).
- So I expect (a) to hold in 2 or 3 pairs, but (b) to fail, because the gap shrinks to the size of
  the seed spread.
- **Predicted verdict: "LN-on not shown better than LN-off"** (~55%).
- What would count against it: (a) and (b) both hold.
- Baseline vs method (a prediction, not a criterion): last-500k 1-1 clear share within ±0.1 of each
  other. Stages cleared per episode is higher for PQN LN-on (γ = 0.99 values progress past 1-1 more
  than DDQN's γ = 0.9).

**Compute.**
- PQN: 6 × ≤ 3 h; slowest measured pqn_mario-type speed 834 steps/s → 1.7 h.
- DDQN: 3 × ≤ 16 h; slowest measured 128 steps/s → 10.9 h.
- Both arrays were approved in the step07c prompt.

**step07c submitted** (after commit bd48de8, which holds the criterion above):
- PQN job 56840622, array 0-5. Tasks 0–2: LN on, seeds 0–2; tasks 3–5: LN off, seeds 0–2.
- DDQN job 56840623, array 0-2. Task i = seed i.
- Both were pending (Priority) at submission. No result has been looked at.

## step07c-amend — walltime fix and amended ablation criterion (2026-12-01T11:30:21+03:00)

**No cand5m result has been looked at.** As of 2026-12-01T11:30:21+03:00:
- no file under runs/cand5m_pqn/ or runs/cand5m_ddqn/ has been opened or read, by me or by any
  script;
- PQN task 56840622_0 is running, and the other tasks are pending.

**1. DDQN walltime.**
- squeue showed every task of 56840623 pending (PD, Priority). So it was cancelled (Omar approved
  this in the step07c-amend prompt) and resubmitted unchanged except for --time=24:00:00.
- The new job is **56840882** (array 0-2, task i = seed i).
- Reason: 16 h was only 1.47× the 10.9 h estimate (128 steps/s), and 06a showed ~40% slowdown on a
  shared node. 24 h is 2.2×.
- The PQN array 56840622 is unchanged.

**2. Amended ablation criterion (replaces the step07c one, which is kept above, marked superseded).**
- **Reason (Omar):** my own step07c prediction expects 1-1 clear share near a ceiling at 5M. A
  ceiling could hide a real LayerNorm effect. Stages cleared per episode has no such ceiling before
  4 (1-1…1-4, then the 2-1 guard).
- **PRIMARY metric:** mean stages cleared per episode, over training episodes as logged (ε as
  logged, i.e. 0.05 after 300k).
  - Per run, S = mean of `stages_cleared` over all episodes in that run's `episodes.csv` whose
    end-of-episode env_steps lies in (E − 500k, E], where E is the run's last logged env step.
  - This is one average over the episodes, not an average of window averages.
- **Decision rule (unchanged): "LN-on > LN-off"** if both hold:
  - (a) S(LN-on, seed s) > S(LN-off, seed s) for all three seed pairs s = 0, 1, 2; AND
  - (b) mean over seeds of S(LN-on) − mean over seeds of S(LN-off) > max(spread_on, spread_off),
    where spread = max − min of the three S values within a condition.
- **Otherwise:** "LN-on not shown better than LN-off".
- **SECONDARY (reported, not decisive):**
  - the 1-1 clear share per 100k window, and its last-500k mean (the old primary);
  - the number of 2-1 guard events per run.
- **Prediction (mine, before results).**
  - At 1M, LN-on cleared 1-1 more often (0.69/0.68 vs 0.48/0.42). The amended metric keeps
    counting past 1-1, so a real lead should show more clearly than in the 1-1 share.
  - I expect (a) to hold in all 3 pairs and (b) to hold, so **"LN-on > LN-off"** (~55%).
  - What would count against it: either (a) or (b) failing.
  - This is the opposite of my step07c prediction for the old metric. The reason is the ceiling
    argument above, not any new data.

## step08a — group decision; cand5m ablation verdict, PQN only (2026-12-01)

**Group decision (1 Dec 2026, logged as given by Omar): we go with PQN.**
- This is the group's decision. Its inputs were:
  - the smoke-test memo, `results/smoke/SUMMARY.md` (step06b: measured cost table, decision table at
    P = 6, H = 48);
  - the step07b update (`docs/status/step07b.md`, `results/smoke/preflight.md`): the pre-flight failed
    narrowly on first clear but passed on share; there was no instability without LN or clipping.
- **The cand5m labels are now final:**
  - baseline = `runs/cand5m_ddqn` (job 56840882);
  - method = `runs/cand5m_pqn/ln_on`;
  - ablation = `runs/cand5m_pqn/ln_off` (both from job 56840622).

**Ablation verdict (amended criterion, f3a7998, applied as written), before DDQN has finished.**
- **Runs.** All 6 tasks of 56840622 COMPLETED (exit 0) at 5,000,192 env steps, git aa81760.
  - 2-1 guard events: 0 in every run. The count from episodes.csv equals summary.json.
  - Non-finite stops: none.
- **S** (mean `stages_cleared` over episodes ending in (E − 500k, E]), seeds 0 / 1 / 2:

  | condition | S | episodes in window |
  |---|---|---|
  | LN-on | 1.2404 / 1.2826 / 1.2706 | 811 / 789 / 787 |
  | LN-off | 0.8922 / 0.8616 / 0.8323 | 918 / 925 / 972 |

  - (a) LN-on is higher in all 3 pairs.
  - (b) The difference of means is 0.4025, larger than the larger spread, 0.0599 (LN-off; LN-on's
    is 0.0422).
- **Verdict: "LN-on > LN-off".**
- S was checked independently with awk on episodes.csv; it agrees to 4 decimals.

**Secondary (not decisive), seeds 0 / 1 / 2:**

| condition | 1-1 clear share, last 500k (mean of 5 windows) | max abs Q raw, whole run (bound with stage bonuses: 3,200) | TD loss raw, last 500k | median pre-clip grad norm |
|---|---|---|---|---|
| LN-on | 0.945 / 0.925 / 0.935 | 1,361 / 1,437 / 1,416 | 525 / 644 / 603 | 9.6 / 10.3 / 10.1 |
| LN-off | 0.804 / 0.856 / 0.759 | 1,465 / 1,420 / 1,465 | 743 / 634 / 836 | 30.7 / 31.2 / 30.2 |

- **No episode cleared more than 2 stages.** In the last 500k, the counts of stages cleared
  (0 / 1 / 2) are:
  - LN-on: 45/526/240, 59/445/283, 51/472/264;
  - LN-off: 183/653/83, 133/787/5, 237/661/74.

  So S measures clearing 1-1 and then 1-2. S's own cap of 4 is far away.
- **The superseded clear-share criterion would have given the same verdict:**
  - (a) all 3 pairs;
  - (b) 0.935 − 0.806 = 0.129 > 0.098.
- **Predictions.**
  - My step07c prediction (a 1-1 ceiling makes (b) fail) was **wrong**: LN-off stays at about 0.8.
  - My step07c-amend prediction ("LN-on > LN-off", ~55%) was **right**.
- **Plot:** `results/smoke/cand5m_ablation_S.png`. Both conditions plateau from about 2M. LN-on sits
  at ~0.9 and LN-off at ~0.75. LN-on climbs again from about 3M to ~1.25; LN-off stays near 0.85.
- **Training curves only.** These are training episodes at ε = 0.05, on 1-1 starts. Nothing has
  been evaluated on 2-1 or with verify.py.

## step08b — repo usable by the whole group (2026-12-01)

**Answer to the step08a question (Omar).** Keep `results/smoke/SUMMARY.md` and the 07b update as the
evidence citation. The group decided on WhatsApp, so there is no group file to cite in the repo.

**1. Remote.**
- `origin` = `git@github.com:Drob99/pqn-mario.git` was added.
- **The push was not done.** `ssh -T git@github.com` gives `Permission denied (publickey)`.
  - `~/.ssh/config` has only the `ksl-internal` key, with no `Host` line, and GitHub does not know
    that key.
  - As instructed, I stopped there. The setup commands are in docs/status/step08b.md.

**2. Training logs in git: `results/data/<experiment>/.../{updates,episodes}.csv.gz`.**
- Written by `scripts/export_data.py`.
- Contents: 56 files, the finished runs of cand5m_pqn, pqn_smoke, pqn_diag, pqn_mario, pqn_stress,
  ddqn_ref and ddqn_explore_go.
- Size: 8,079,061 bytes (7.7 MiB), from about 28 MB of CSV.
- cand5m_ddqn is still running. It is added by re-running the export after it finishes (only runs
  with a summary.json are exported).
- A fresh clone is 18 MB of files plus 20 MB of `.git`, well under 100 MB.
- Checkpoints stay out of git.

**3. `README.md` (draft) and 4. `docs/TEAM.md`.** Written; see the walkthrough.

**step08b finished (2026-12-01).** Omar set up a deploy key with write access; the repo is private.
`git push -u origin --all` pushed `main`, and `git ls-remote origin` shows `refs/heads/main` at fc84ebc,
equal to the local HEAD. Rule kept in docs/TEAM.md: never commit `results/smoke/*` regenerated in a
clone without checkpoints.

## step08c — Variation 1: λ = 0 vs λ = 0.65 (pre-registration, 2026-12-01)

**Why (Omar).**
- The PQN paper calls λ-returns "an important design choice over one-step TD". It reports λ = 0.65
  beating λ = 0 "by a significant margin" on Atari-10 (§5.5, Fig. 6c).
- In Mario, penalties often come several steps after the move that caused them (a jump into a gap,
  a missed enemy). A target that looks several steps ahead could matter here too.
- **Owner of the analysis:** Abdou. I submit the runs only and do not analyse them.

**Runs (config only; one change from the method).**
- λ = 0 arm: `runs/var_lambda/lam0/<seed>`.
  - Grid `var_lambda` (scripts/train_pqn.py `VAR_LAMBDA_GRID`): pqn_mario, LayerNorm on, clipping
    10, **lam = 0.0**.
  - Seeds 0, 1, 2; 5M env steps; checkpoints every 250k; from scratch; the 2-1 guard is on; no 2-1
    evaluation.
- λ = 0.65 arm: the existing method runs `runs/cand5m_pqn/ln_on/<seed>` (job 56840622, commit
  aa81760).
  - A 2,000-step check run's config differs from theirs only in `lam` (0.65 → 0.0) and the expected
    `total_steps`, `device` and `experiment`.
  - The code paths are unchanged since aa81760. The only later changes are a grid entry, the export
    script and analysis scripts.
- λ = 0 means R_t = r_t + γ (1 − terminal_t) max_a Q(s_{t+1}, a): one-step Q-learning targets.
  `test_lambda_zero_is_one_step` checks this at γ = 0.99.

**Pre-registered criterion (same rule as the ablation, f3a7998).**
- **Primary metric:** S = mean `stages_cleared` over training episodes ending in (E − 500k, E], where
  E is the run's last logged env step.
- **"λ 0.65 > λ 0"** if both hold:
  - (a) S(λ 0.65, seed s) > S(λ 0, seed s) for all three seed pairs s = 0, 1, 2; AND
  - (b) mean over seeds of S(λ 0.65) − mean over seeds of S(λ 0) > max(spread_0.65, spread_0),
    where spread = max − min of the three S values within a condition.
- **Otherwise:** "λ 0.65 not shown better than λ 0".
- **Secondary (reported, not decisive):** 1-1 clear share per 100k window (and its last-500k mean),
  and guard events per run.
- **Known values of the λ 0.65 arm** (step08a): S = 1.2404 / 1.2826 / 1.2706, spread 0.0422.
  So (b) needs the λ 0 seeds' mean to be below ≈ 1.27 − max(0.042, spread_0). Their spread is
  unknown until the runs finish.

**Prediction (Omar's, logged as given): "λ 0.65 > λ 0".**
- What would count against it: (a) or (b) failing.
- That includes λ 0 matching or beating λ 0.65.

**Compute.**
- 3 tasks × ≤ 3 h = ≤ 9 GPU-h. The slowest cand5m ln_on speed, 864 steps/s, gives 1.6 h.
- A100 or V100, 12 CPUs, 64 GB. Approved in the step08c prompt.

**step08c submitted** (after commit 4149a91, which holds the criterion above):
- Job **56868178**, array 0-2: task i = λ 0, seed i. Pending (Priority) at submission, 2026-12-01 ~17:13.
- Logs: `runs/var_lambda/lam0/<seed>/`; Slurm output in `runs/var_lambda/var_lambda-56868178_<i>.out`.
- No result has been looked at. Analysis: Abdou.

## step08d — history cleaned before teammates clone (2026-12-01)

**Rule from now on (Omar; added to the local CLAUDE.md, "Working protocol" item 8).** No Co-Authored-By,
"Generated with Claude Code", Claude-Session or any other AI attribution line in commit messages or
PR text. `~/.claude/settings.json` now has `"attribution": {"commit": "", "pr": ""}`.

**What changed (one approved history rewrite + force-push).**
- **Backup first.**
  - `/ibex/user/abdaob0b/cs224-mario-backup-2026-12-01.bundle` (17.6 MB, all refs, old HEAD
    3b2ba3b). `git bundle verify` passes and a clone of it has 49 commits.
  - The rules file was copied to `/ibex/user/abdaob0b/CLAUDE.md.bak`.
- **The rewrite** was done in a fresh clone with `git filter-repo` 2.47.0 (installed with
  `uv tool install`, outside the project venv).
  - The rules file was removed from every commit.
  - 49 attribution lines were removed (all `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`).
  - 5 content lines naming the rules file or the assistant were reworded neutrally (Omar's choice).
  - Authors, committers and dates are unchanged (compared commit by commit).
  - The final tree is identical to the old HEAD minus the rules file.
- **One commit was dropped:** d13f018 (step01 housekeeping), which changed only the rules file. Its
  PROJECT_LOG citation was reworded.
- **Hash citations.**
  - 79 citations of 26 old hashes in PROJECT_LOG.md, docs/ and results/ were replaced with the new
    hashes, in commit b05eee5.
  - `docs/history_commit_map.txt` lists old → new for all 49 commits. Use it for the `git_commit`
    fields in `runs/**/summary.json`, which were written at run time and keep the old hashes.
- **The step00 commit is now 0caf77d** (was 83456df). Starter checks use
  `git diff --stat 0caf77d -- starter/`.
- **Force-pushed** with a lease on 3b2ba3b. `git ls-remote origin` showed refs/heads/main = b05eee5.
- **Working repo.** Reset to origin/main; the rules file was restored from the .bak and is now
  git-ignored.
  - `runs/` was untouched: 405 finished-run files have the same path, size and mtime.
  - Jobs 56840882 (DDQN) and 56868178 (var_lambda) kept running and logging.
  - 56868178 started at the old 3b2ba3b. Its summary.json will record the new HEAD when it
    finishes, because `git_commit()` is called at the end. The training code is identical in both.

## step09 — pre-registration and conditions, before any new result (2026-12-01, ~18:10)

**Group.**
- Omar (lead), Muhammet and Abdou (Ibex); Selim and Ans (no Ibex).
- Deadline: Fri 4 Dec 23:59, on Blackboard.
- Task files are in `docs/tasks/`. They are git-ignored, because they are shared on WhatsApp.
- `docs/report_plan.md` and `docs/group/*.pdf` were committed unchanged (step09a, ab8b107).

**Frozen in this commit, before the results they govern:**
- `docs/conditions.md`: the six condition ids, with their paths and status.
- `docs/preregistration.md`:
  - (a) Submission rule: highest-S seed of `pqn`, final checkpoint. This selects **seed 1** (S 1.2826).
  - (b) Variation 1 criterion: unchanged from f3a7998.
  - (c) Variation 2: gap fraction f with thresholds 0.75 / 0.25, plus the 08a criterion (a)/(b).
  - (d) Held-out protocol on 2-1: K = 10, NOOP starts with fixed n_i, every `pqn`/`ddqn` checkpoint,
    final checkpoints for the others, a random reference, mean ± std over seeds.
  - (e) `verify.py` run once on the submission.

**Check before freezing.**
- No 2-1 or `verify.py` number exists for any checkpoint governed by these rules.
- The only `verify.py` outputs are on `pretrained.pt` and the four 1M smoke models; none reached 2-1.
- The 06a evaluation used 3-1 and 1-1.
- Every summary has 0 guard events, and no episode ever left world 1.
- At commit time var_lambda (56868178) was still running and unread.

**Provenance fix.**
- `src/pqn.py` and `scripts/ddqn_ref.py` now read `git_commit` at the start of a run, not at the end.
- Five past runs had recorded a commit that landed during the run, but the training code was the
  same at both commits. Listed in `docs/history_commit_map.txt`.
- The running jobs (56840882, 56868178) are untouched and will record their end-time HEAD.

## step09b — pre-registration of Experiments B and C, configs (2026-12-01, ~18:50)

**Context.** The group adopted Selim's proposal:
- A = LayerNorm placement (§c; runs after Selim's PR, step 11);
- B = λ sweep (Abdou's account);
- C = number of update epochs (Omar's account).

The updated task files are in `docs/tasks/` (ignored), and the report plan was committed in
step09b-0 (b37ac4f).

**Frozen before any B or C run starts:** `docs/preregistration.md` §f–§j.
- (f) B: each λ ∈ {0, 0.35, 0.5, 0.9, 1} vs `pqn`, with the two-sided 08a criterion.
- (g) C: E = 2, 4 vs E = 8 per env step (two-sided 08a criterion). Wall-clock and per-update
  curves are descriptive only.
- (h) Activation norms: descriptive.
- (i) Priority tiers, and "every started run is reported".
- (j) Held-out: final checkpoints only, protocol as §d.

§a–§e are byte-identical.

**Configs.**
- `scripts/train_pqn.py` `CONFIGS`: `pqn_mario` plus `pqn_lambda{0,035,050,090,100}` and
  `pqn_epochs{2,4}`.
- Grids: `lambda_sweep` (12 tasks, §i order λ 1 → 0.9 → 0.35 → 0.5) and `var_epochs` (6 tasks,
  E = 2 first).
- `test_variation_configs` checks:
  - each config differs from `pqn_mario` in exactly one field;
  - `pqn_mario` equals the cand5m ln_on config;
  - `pqn_lambda0` equals the step-08c config;
  - the grid order.
- The old grids are unchanged (`--print-grid` output identical).

**Dry run (one synthetic 512-transition rollout).** Optimizer steps per update phase are +8 / +16 /
+32 for E = 2 / 4 / 8, which equals E × 4 minibatches.

**Limits** (`sacctmgr` QoS `global_limits`, matching the Ibex policy page): per user at most 24 GPUs,
1,300 CPUs, 16 TB and 1,300 running jobs. In use at 18:45: 5 GPUs and 44 CPUs.
`slurm/var_epochs.sbatch` uses array 0-5%6, the same resources as cand5m_pqn, and 3 h.
Not submitted: waiting for Omar's approval.

**step09b submitted.**
- Omar approved, and the pre-registration commit cdf534f was confirmed on origin/main first.
- `sbatch slurm/var_epochs.sbatch` gave job **56875247** at 2026-12-01 18:59:25 (array 0-5%6).
  Tasks 0–2 are E = 2, seeds 0–2; tasks 3–5 are E = 4, seeds 0–2.
- At submission: task 0 running, tasks 1–5 pending (Priority).
- var_lambda 56868178: all 3 tasks COMPLETED (unread; analysis is Abdou's).

## step10 — report skeleton (2026-12-01)

- `docs/writing_style.md` was committed alone (step10-0, 26c1fcc). The local CLAUDE.md gained "Report
  prose follows docs/writing_style.md."
- The `report_plan.md` copied into incoming/ was byte-identical to the committed one, with no rule 9,
  so it was not re-committed (question for Omar).
- **`report/`.**
  - KOMA scrartcl, 11pt, A4, 2.2 cm margins.
  - Fonts: Libertinus (serif, sans, mono and maths, Type 1 via pdfLaTeX).
  - Palette: `palette.md` / `palette.tex`.
  - Headings: Slate, via titlesec, with a thin rule under each section title.
  - Packages: claimbox (tcolorbox, Sand), booktabs, cleveref, hyperref (Slate links).
  - References: biblatex author–date with biber.
  - No table of contents.
- **One file per owner** in `sections/`. Tables are in `tables/` (tabular only), figure slots in
  `figures/`.
- **Build:** TeX Live 2022 is an Ibex module. With placeholders the body fills **8 pages**; the
  references are on page 9.
- **`refs.bib`:** only fields read from a source we checked. Two gaps remain: Double DQN's AAAI
  booktitle/pages, and the page range of Machado et al. (JAIR 61).

## step09d — Experiment B from Omar's account (2026-12-02)

- **2026-12-02:** Abdou has no Ibex access, so B runs from Omar's account per the §i fallback.
  The criteria are unchanged (docs/preregistration.md §a–§j are not edited).
- `slurm/var_lambda_sweep.sbatch` is a copy of `var_epochs.sbatch` with:
  - the job name;
  - `--array=0-11%12`;
  - `--output runs/var_lambda/`;
  - `--grid lambda_sweep --experiment var_lambda`.

  Its 12 tasks are in §i order: λ = 1, 0.9, 0.35, 0.5, each × seeds 0–2. Outputs go to
  `runs/var_lambda/lam{100,090,035,050}/<seed>/`.
  The new name keeps `slurm/var_lambda.sbatch` (the step-08c λ = 0 script, as run) unchanged.
- **Usage at 01:36:** DDQN 56840882 and Experiment C 56875247 are all COMPLETED. Only the 8-CPU
  allocation is running (0 GPUs). B needs 12 GPUs and 144 CPUs, within the per-user limits of 24 GPUs
  and 1,300 CPUs, so the throttle is %12.
- **Submitted** (Omar approved after three checks: the non-comment diff shows only job name, array, output and
  grid; the tree was clean with HEAD = origin/main = 12d0e5b; the end is before Wed 08:00 if the tasks start by
  05:00, because of the 3 h limit). `sbatch slurm/var_lambda_sweep.sbatch` gave job **56893916** at
  2026-12-02 01:38:43, array 0-11%12, pending (Priority) at submission.

## step09c — checkpoint read access for Muhammet (2026-12-02)

- This is option A from step 09, approved: `setfacl -m u:annayem:x /ibex/user/abdaob0b`
  (traverse only). The getfacl output now has the line `user:annayem:--x`, with mask `--x` and
  `other::---`. Abdou has no Ibex account, so only one user is added.
- **Audit before opening.** No tokens, keys, `.env` files or credentials were found anywhere.
  CLAUDE.md, CLAUDE.md.bak, .bashrc.bak and docs/tasks/*.md were already 600.
- **Made private (Omar approved).**
  - chmod 600: the history bundle, claude-settings.json.bak, idents_before.txt and idents_after.txt;
  - chmod 700: pqn-mario-clean/ and cs224/ (hw6);
  - chmod o-rx: cs224-mario/.git.
- **What annayem can now read:** 22,719 files, of which 22,700 are inside cs224-mario
  (21,624 in .venv, 757 in runs) and 19 are in .cache/uv (the git-filter-repo wheel).
  - That includes 538 `.pt` files.
  - The submission checkpoint `runs/cand5m_pqn/ln_on/1/checkpoints/final.pt` is readable at every
    level of its path.
- **Two leftovers, not changed** (they need Omar's OK): `.cache/` (public package files) and
  `cs224-mario/.claude/scheduled_tasks.lock` (a Claude Code session lock).
- `docs/checkpoint_access.md` lists every checkpoint path that §d/§j need, and Muhammet's own check.
- 2026-12-02 02:04 (Omar approved): chmod 700 on /ibex/user/abdaob0b/.cache and cs224-mario/.claude. annayem can now read only cs224-mario working files: 22,711 files (.venv, runs, results, docs, dcgm, scripts, report, src, slurm, starter, share, submission, 5 top-level files). The submission checkpoint is still readable.

## step10c — report setup fixes (2026-12-02)

- **American spelling.** docs/writing_style.md and report_plan.md (with rule 9) were committed in
  9061ed4. In report/: colour→color, grey→gray, babel british→american, cleveref
  capitalise→capitalize (76f715d).
- **refs.bib.** Double DQN is now AAAI 30(1), pp. 2094–2100, doi 10.1609/aaai.v30i1.10295. Machado et
  al. gained pp. 523–562. Both were checked by Omar on the publisher pages.
- `report/README.md` was added.
- **useprefix=true (Omar).** The citation prints "van Hasselt et al. (2016)", and the entry sorts
  under V.
- **Build.** Body 8 pages, references on page 9; 0 overfull boxes; biber clean.

## step10d — re-sync audit (2026-12-02)

- step10d: re-sync audit. Read-only, nothing merged or checked out. The details are in
  docs/status/step10d.md.
  - The λ sweep 56893916 finished: 12/12 COMPLETED, exit 0:0.
  - The interim export (step 10b) was not done.
  - `abdou/lambda-sweep` holds a second, independent λ sweep (KW61144), at the official paths.
  - `selim/ln-placement` holds Variation 2 runs made on KW61145 with his branch code.
  - No direct pushes to main since 5b2d4bc.

## step10b — export of the official Ibex runs (2026-12-02, ~13:25)

**Decision (Omar, 2026-12-02 13:00).** The reported runs are the Ibex runs from main:
- `ddqn` (56840882);
- `pqn_lambda0` (56868178);
- the λ sweep (56893916);
- epochs (56875247).

Branch runs are replications: Abdou on KW61144, Selim on KW61145, and Muhammet's Ibex job 56891603
on `abdou/analysis`. Their owners move them to `results/replication/` in their own PRs. No branch was
touched.

- **Completion check** (one-off read-only script, not committed). For each of the 24 runs:
  - `total_env_steps` is 5,000,192 (PQN) or 5,000,000 (DDQN: 1 env, stops exactly at the budget);
  - `checkpoints/final.pt` is present;
  - `stopped_nonfinite_at` is null;
  - there are 0 non-finite values in `updates.csv`;
  - there are 0 guard events.

  `sacct`: 56840882, 56868178, 56875247 and 56893916, all 24 tasks COMPLETED 0:0.
- **`scripts/export_data.py`.** `EXPERIMENTS` gains `var_lambda` (lam0 plus the 4 sweep values) and
  `var_epochs`; `cand5m_ddqn` was already there. Nothing else changed.
- **Export.**
  - 101 files were written. The 56 existing ones are byte-identical (no git change).
  - The 45 new ones are: `cand5m_ddqn` 3 episodes files, `var_lambda` 30 files, `var_epochs` 12 files.
    They total 16,460,226 bytes; `results/data/` is now 24.5 MB.
  - Round trip: each new .gz decompresses to exactly its `runs/` CSV (0 mismatches).
- **24 `summary.json`** of the official runs were committed. `*.pt` stays ignored.
- **`docs/conditions.md`:** the statuses are updated, plus a replications table.
- No S, comparison, verdict or plot was computed or looked at in this step.

## step11 — Selim's LN-placement code on main; Variation 2 official runs on Ibex (2026-12-02)

**Variation 2 official runs on Ibex; Selim's KW61145 runs are a replication.**

- **Integration.** Selim's code commits were cherry-picked with `-x` onto `integrate/ln-placement`
  (from main 12cdb61); Selim stays the author.
  - bc1689e → 7633025 (fixtures), 2077969 → 57257cf (switch), 19525b4 → 77b6ea8 (tests).
  - 1caa441 was **not** taken: its only hunk is prose in `docs/walkthroughs/selim-02.md` (a note on
    the Linux test run), with no code or test hunk.
  - **0 conflicts.**
  - Diff vs main (8 files, all on the allowed list): src/pqn_net.py, src/pqn.py, scripts/train_pqn.py,
    scripts/test_pqn.py, tests/test_ln_placement.py, tests/fixtures/pqn_net_keys_{all,none}.json,
    docs/walkthroughs/selim-02.md.
  - Merged with `--no-ff` as **71e661f** and pushed.
- **Backward compatibility.** The new code (71e661f) and a worktree of main (12cdb61) loaded the final
  checkpoints of `pqn` seed 0 and `pqn_noln` seed 0 (`load_checkpoint`, strict). Q-values on 256 fixed
  observations (seeded generator 1234) were **bit-identical**: max |ΔQ| = 0.0 and `torch.equal`, for
  both.
- **Grids.** The `--print-grid` md5s of smoke, diag, mario, stress, cand5m, var_lambda, lambda_sweep
  and var_epochs are unchanged. `pqn_ln_dense` and `pqn_ln_conv` differ from `pqn_mario` in exactly
  `placement` (`test_variation_configs`, `test_configs_and_old_saved_config`).
- **Tests:** `PQN_TESTS_OK`, `LN_PLACEMENT_TESTS_OK`.
- **Smoke run.** `pqn_ln_dense`, 20,480 env steps on CPU.
  - Same updates.csv, episodes.csv and summary.json fields as the official runs; all finite.
  - Exactly one LN module, `head.1` LayerNorm(512); none in the convs.
- **Known gap, not changed** (the file is outside step 11's allowed list). `submission/agent.py`
  `load_policy` builds the network from `use_layernorm` only, so it cannot load `pqn_ln_dense` or
  `pqn_ln_conv` checkpoints: a strict load fails on the LN keys. `src/pqn.py` `load_checkpoint` loads
  them correctly. This matters if held-out evaluation (§j) of Variation 2 uses `submission/agent.py`.
- **`slurm/var_lnplace.sbatch`** is a copy of `var_epochs.sbatch`. Non-comment changes: the job name,
  `--array=0-5`, `--output runs/var_lnplace/` and the grid/experiment. Tasks 0–2 are `pqn_ln_dense`
  (§i tier 1), tasks 3–5 `pqn_ln_conv` (tier 2). Not submitted yet: waiting for Omar's approval.
- **Submitted** (Omar approved): `sbatch slurm/var_lnplace.sbatch` gave job **56936209** at
  2026-12-02 16:15:42, from main 02851fc (HEAD = origin/main, tree clean, no other pending task).
  All 6 tasks were pending (Priority) at submission.
  - Tasks 0–2: `pqn_ln_dense`, seeds 0–2. Tasks 3–5: `pqn_ln_conv`, seeds 0–2.
  - Expected ~1.3–1.9 h per task once started.
- **For step 12 (Omar):** fix the `submission/agent.py` gap above, so that `load_policy` can load
  `pqn_ln_dense` and `pqn_ln_conv` checkpoints. Not fixed now, by decision.
- **GitHub CLI.** gh 2.106.0 is installed at `~/.local/bin/gh` (no sudo): the official linux_amd64
  tarball from the v2.106.0 release, sha256 a476449f…a033, `sha256sum -c` against
  gh_2.106.0_checksums.txt OK. Omar logged in himself; no token was read or set here.
- **PR #4 opened** (not merged): `muhammet/eval-heldout` → main, "muhammet: held-out evaluation
  harness", https://github.com/Drob99/pqn-mario/pull/4. It shows the 5 expected files.

## step11b — implementation audit against the paper (2026-12-02)

- `docs/theory_audit.md` answers the "verify" rows of Omar's theory check from our code (file:line).
  It is read-only: no code changed.
  - Optimizer: Adam, eps 1e-8, constant lr 2.5e-4.
  - LN: affine, eps 1e-6, per-pixel over 64 channels / over 512.
  - DDQN: γ 0.9, SmoothL1, hard sync every 2,000 updates.
  - λ-returns: Peng-style (never cut), detached; the 2-1 truncation is bootstrapped.
  - Lost life: terminal in training. The held-out episode ends at the first death.
- **Descriptive only, no verdict:** S (last 500k) ddqn 0.7756 / 0.8014 / 0.8367 vs pqn 1.2404 /
  1.2826 / 1.2706; wall-clock 10.6–11.2 h vs 1.35–1.61 h.
- Three rows need the paper PDF, which Ibex cannot read: Table 5's optimizer and lr decay, "Peng's"
  naming, and the authors' lost-life handling.

## step11c — supplementary DDQN baseline γ = 0.99 (2026-12-02)

**Decision (Omar, 2 Dec 17:40).** The official baseline stays `cand5m_ddqn` (starter config, γ = 0.9). The
supplementary `ddqn_g099` isolates the discount, because PQN uses γ = 0.99.

- **Theory audit.** The open rows are answered (`docs/theory_audit.md`):
  - RAdam in the paper and the authors' code (`pqn_atari.py` l.196) vs our Adam: a **stated deviation**.
  - Epsilon is not given in Table 5.
  - `LR_LINEAR_DECAY` = False: matches.
  - "Peng's Q(λ)" is our identification, not the paper's name.
  - Authors' lost life: `episodic_life: True` (purejaxql 47af6d7, `pqn_atari.yaml` l.21), i.e. a lost
    life ends the episode for learning. Same as ours.
- **Pre-registration §k committed first** (5adc884), before any code or run. §a–§j are unchanged
  (append-only diff: +31/−0).
- **Config.**
  - `scripts/ddqn_ref.py configure_starter(..., gamma=None)` and `--gamma`. `None` keeps the starter's
    0.9; a value replaces only `gamma` in `dataclasses.replace(train.CONFIG, ...)`. `starter/` is
    untouched.
  - `tests/test_ddqn_gamma.py` checks that the g099 config differs from the official one only in `gamma`,
    and that `gamma=None` reproduces the config recorded in `runs/cand5m_ddqn/0/summary.json`:
    `DDQN_GAMMA_TESTS_OK`.
- **Sbatch.** `slurm/ddqn_g099.sbatch` is a copy of `cand5m_ddqn.sbatch`. The non-comment diff is the
  job name, the output dir and `--experiment ddqn_g099 --gamma 0.99`. Same resources: 24 h, 4 CPUs,
  A100|V100, snapshots every 250k.
- **Smoke.** 2,000 steps, seed 2, CPU: the config records γ 0.99 and nothing else changed;
  `final.pt` and `episodes.csv` were written; 0 guard events. (Learning starts at 5,000 steps, so
  the smoke does not reach a γ-dependent update.)
- Not submitted yet: waiting for Omar's approval.
- **Submitted** (Omar approved, conditional on the config test). `tests/test_ddqn_gamma.py` was re-run
  first: `DDQN_GAMMA_TESTS_OK` (only gamma differs).
  - HEAD = origin/main = 0b349a0, tree clean apart from the untracked `runs/var_lnplace/`.
  - `sbatch slurm/ddqn_g099.sbatch` gave job **56941287** at 2026-12-02 18:17:45, array 0-2 (seed = task).
  - All 3 tasks were pending (Priority) at submission.
  - Expected end ~10.6–11.2 h after start; 24 h limit.

## step11d — merge round 1 (2026-12-02 ~18:40)

**Omar's decisions in this round.**
- `docs/status/<owner>-*.md` counts as the owner's file.
- PR #4's 2-1 test must go: nothing runs on 2-1, not even an untrained network.
- `report/palette.md` is the single source of truth for figure colors and line styles. No figure PNGs
  before the final export (step 12). This answers Ans's Q6.

| PR | owner | files vs main | tests (clean worktree) | outcome |
|---|---|---|---|---|
| #5 selim/activation-norms | Selim | scripts/activation_norms.py, tests/test_activation_norms.py, docs/{walkthroughs,status}/selim-02b.md | ACTIVATION_NORMS_TESTS_OK (hooks leave Q bit-identical; CPU; `load_checkpoint`) | **merged, baa8cc8** |
| #1 ans/figures | Ans | tests/test_update_count.py, docs/{walkthroughs,status}/ans-01, ans-02b | UPDATE_COUNT_TESTS_OK | **merged, d42e9f7** |
| #4 muhammet/eval-heldout | Muhammet | scripts/eval_heldout.py, tests/test_eval_heldout.py, slurm/eval_heldout.sbatch, docs/walkthroughs/muhammet-01/02 | 4/5 pass; `test_2_1_env_with_untrained_network` not run (2-1 rule) | open; comment: remove the 2-1 test |
| #2 ans/figure-pipeline | Ans | make_figures.py, palette.py, test_figures.py, figure PDFs/PNGs, docs | FIGURE_TESTS_OK | open; comment: palette.py = report/palette.md; no results/figures/*.png |
| #3 ans/claims | Ans | #2 + report/tables/claims.tex, docs | FIGURE_TESTS_OK, UPDATE_COUNT_TESTS_OK | open (stacked on #2); same comment |

- **PR #4 against §d.** Episode 0 has no no-ops; n_i = 28 19 9 22 13 16 2 11 22; `make_env('2-1',
  one_stage=True, shaped=False)`; random reference with seed 2000+i; the CSV schema is as in
  docs/tasks/muhammet.md. The loader is `submission/agent.py` (it cannot load ln_dense/conv until
  step 12). `ddqn_g099` is not in its conditions yet.
- **No replication PRs and no Abdou PR were open.** No file over 5 MB and no .pt/.npz in any PR. No
  PR touched src/, runs/, results/data/, results/analysis/, docs/conditions.md, docs/preregistration.md
  or scripts/export_data.py.
- **The #2/#3 comment also asks to drop the draft `report/figures/*.pdf`.** That went beyond Omar's
  wording (they are on Ans's list); flagged to Omar.
- **After merging,** on main d42e9f7: PQN_TESTS_OK, ACTIVATION_NORMS_TESTS_OK, DDQN_GAMMA_TESTS_OK,
  LN_PLACEMENT_TESTS_OK, UPDATE_COUNT_TESTS_OK.
- Running jobs untouched: ddqn_g099 56941287 (tasks 0, 1 running, 2 pending). Variation 2 56936209
  finished: all 6 tasks COMPLETED 0:0 (17:33–18:03); exported in step 12.

## step11e — PR comment correction and read-only checks (2026-12-02 ~19:05)

- **Comment correction (Omar).** The draft `report/figures/*.pdf` may stay. Only two changes are
  requested from Ans: `palette.py` = `report/palette.md`, and remove `results/figures/*.png`.
  Posted on #2 (issuecomment-7351227714), with a pointer on #3 (issuecomment-7351228736).
- **Palette on main.** `scripts/palette.py` is **not on origin/main** (df0ce2f); it exists only on
  Ans's unmerged #2/#3. Nothing to compare on main.
- **Tests on main.** scripts/test_pqn.py, scripts/test_vec_env.py and tests/test_{activation_norms,
  ddqn_gamma,ln_placement,update_count}.py. test_vec_env was not run in 11d. It is run now:
  `VEC_ENV_TESTS_OK` (all envs start at 1-1).
- **Replication branches (read-only).** No file over 5 MB, no .pt/.npz.
  - abdou/lambda-sweep: 38 run outputs at official paths; 7 other files outside the list.
  - abdou/analysis (Muhammet's commits): 36 run outputs; 2 other files.
  - selim/ln-placement: 20 run outputs; 2 other files; 8 on his list (his code is already on main via
    step 11, except `selim-01.md`).
  - Destinations are under `results/replication/<owner>/<same subpath>`; list in
    docs/walkthroughs/step11e.md.
- **var_lnplace complete.**
  - 6/6 at 5,000,192 env steps, `final.pt` present, no non-finite stop, 0 guard events.
  - All recorded commit 9709a48 (= docs-only on top of 71e661f).
  - sacct 56936209_0–5: COMPLETED 0:0, 16:19–18:03, elapsed 1:14–1:38.
- **ddqn_g099 health (56941287).** All 3 tasks running (started 18:23, 18:26, 18:34; task 2's HEAD
  was df0ce2f, but b500e9a..df0ce2f changes no src/, ddqn_ref.py or starter/).
  - The logs have 2 lines only (starter evaluation off, so the starter prints nothing). There is no
    loss or update counter in any log.
  - Instead: episodes advance (18:59: 295k / 252k / 185k env steps). The 250k snapshots of seeds 0
    and 1 record γ 0.99, have all weights finite, and differ from the seeded initial weights in 10/10
    tensors. Their Q on 64 fixed random observations is 120–184 (seed 0) and 513–641 (seed 1), vs
    −0.03…0.05 for an untrained net. So learning updates have run and are finite.
- **Ans's open questions.** They are on `ans/claims` (dd906a7), not on `ans/figure-pipeline` (whose
  older version has no question section) and not on main. Printed in chat.

## step11f — backfill 11e status, PR #6, re-review, merge round 2 (2026-12-02 ~21:00)

- **Rule (Omar):** every STATUS REPORT is saved to `docs/status/stepNN.md`; CLAUDE.md wins over a
  prompt's file list. `docs/status/step11e.md` was backfilled (e35f15f).
- **PR #6 (Selim, replication) merged, cfba5a7.**
  - 23 added files, all under `results/replication/selim/` or `docs/{status,walkthroughs}/selim-rep.md`.
    No .pt/.npz; the largest is 618 KB.
  - The 20 data/summary files are sha256-identical to their old paths on `selim/ln-placement`.
  - The 18 run files differ from the official Ibex `runs/var_lnplace` files: an independent run on host
    KW61145 (64 CPUs; README: 4× RTX A6000), no Slurm id, commit 1caa441, 5,000,192 env steps each.
  - S (last 500k; `scripts/analyse_cand5m.py facts`), replication only: ln_dense 1.1119 / 0.9532 / 1.1838;
    ln_conv 0.8973 / 0.8647 / 0.8319. This equals Selim's preview to 2 decimals. Official var_lnplace S is
    not computed here.
- **Official var_lnplace provenance.** `git merge-base --is-ancestor 9709a48 origin/main` → yes
  (9709a48 "step11: walkthrough and status; gh installed; PR #4 opened").
- **PR #2 (Ans) merged, 10ad43c,** after retargeting its base from the merged `ans/figures` to `main`.
  `palette.py` equals `report/palette.md` (9/9 names and hexes, 4/4 line styles); no PNGs; tests passed
  on the PR head.
- **PR #3 (Ans) not merged.** Retargeted to main. GitHub reports CONFLICTING/DIRTY: criss-cross
  history (it merged main at 12cdb61 and contains #2), with both sides adding the figure PDFs.
  `git merge-tree` is clean, and the effective change is 7 Ans files. A comment asks him to merge
  origin/main and push.
- **PR #4 (Muhammet): waiting** (no new commits since 11d; the 2-1 test is still there).
- No new PR from Abdou or for `abdou/lambda-sweep` / `abdou/analysis`. `abdou/analysis` has 3
  commits, all by Muhammet Annayev (560ede3, 5a5010f, 0efdb4a). No `analyze_conditions*` file on any
  remote branch.
- **Main after merges (10ad43c).** PQN, VEC_ENV, ACTIVATION_NORMS, DDQN_GAMMA, LN_PLACEMENT and
  UPDATE_COUNT tests are OK.
- **`tests/test_figures.py` FAILS on main:** `AssertionError: ({'ddqn_g099'}, {'ddqn_g099'})`.
  `test_style_table` requires every condition id in `docs/conditions.md` to be in `STYLE` and `PATHS`.
  The `ddqn_g099` row (step 11c) is newer than Ans's branch, so the test passed on the PR head and fails
  after the merge.
  - My process gap: I tested PR heads, not the merge result.
  - From now on, tests run on the merge result (`git merge-tree` → worktree) before merging.
  - Not fixed: it needs Ans's file and a palette decision for `ddqn_g099` (no entry in
    `report/palette.md`). Question to Omar.

## step11g — merge round 3 (2026-12-02 ~22:00)

- **Rule applied:** every merge candidate is tested on its merge result (`git merge-tree --write-tree`,
  then a detached git worktree; `test_pqn.py` needs a real checkout because it calls `git status`).
- **Omar's ddqn_g099 style (answer to 11f Q1):** the ddqn color (WarmGrey), a dashed line and an open marker,
  in report/palette.md, scripts/palette.py and STYLE/PATHS (PATHS -> results/data/ddqn_g099). palette.md gives
  dashed only to `pqn_noln` (PQN family), so there is no DDQN-family conflict.
- **PR #3 (Ans) held.** Ans merged main (621c90f) and applied Q1–Q14 (04f14cc). GitHub MERGEABLE/CLEAN.
  Effective diff = 7 Ans files, no PNGs, no code. The merge result passes 7/8 test files; test_figures fails
  (`ddqn_g099` has no STYLE/PATHS, and is not in palette.md). A comment relays Omar's style rule and warns that
  the palette test derives the line style from the first word of the "use" column, so `ddqn_g099` needs its
  own role (e.g. "supplementary dashed"). Ans's new questions N1–N5 went to Omar.
- **PR #4 (Muhammet) merged, 4b8541f.** The 2-1 test now only constructs `make_env(start='2-1')` and checks
  the Discrete/Box spaces (no reset, no step, no network). The merge result passes 8/9 test files incl.
  EVAL_HELDOUT_TESTS_OK; test_figures fails as on main. main's tree equals the tested tree.
- **Abdou / Muhammet replication:** waiting. No new PR, branches unchanged, no `analyze_conditions*` anywhere.
- **Replication provenance:** `git diff 1caa441 9709a48 -- src/ scripts/train_pqn.py` is empty (also
  starter/, env.sh, requirements.lock.txt). The recorded configs are identical in 6/6 official vs Selim
  pairs. Nothing on the training path differs.
- **ddqn_g099 (56941287), at 21:54:** 1.67M / 1.55M / 1.43M env steps (33 / 31 / 29%), at 132 / 126 / 120 steps/s.
  ETA Dec 3 ~04:55 / 05:32 / 06:08.
- **Main 4b8541f:** 8/9 test files OK; test_figures still fails (ddqn_g099, waiting on #3).
  starter/ diff vs 0caf77d is empty.

## step11h — main green again (ddqn_g099 style), PR #3 merged, main-checkout lag (2026-12-02 ~22:20)

- **Rule (Omar):** after every push, fast-forward `/ibex/user/abdaob0b/cs224-mario` with
  `git pull --ff-only`, unless one of our Slurm tasks is PENDING; say so in the report. Done this step:
  squeue showed only running tasks (56941287_0–2, an interactive shell). 4b8541f..d8f3f2f, step11g.md
  now present there.
- **PR #7 (ours) merged, e43448d.** It gives `ddqn_g099` WarmGrey, a dashed line and marker x.
  - `report/palette.md` gets a second WarmGrey line, `ablation line style, supplementary baseline ...
    (ddqn_g099)`. The palette test reads the role from the first word of "use" and knows only 4 roles:
    "baseline" would force dotted, and a new word would be skipped unchecked.
  - `scripts/palette.py` gets one STYLE line; `scripts/make_figures.py` gets one PATHS line (`ddqn_g099`).
  - 8/8 test files on the branch. Negative check: dotted `ddqn_g099` is rejected by the palette test.
- **PR #3 (Ans) merged, 3e6691b.**
  - The first merge, pinned to 04f14cc, was refused ("Head branch was modified"). Ans had pushed
    ans-03d (his own style with a "supplementary" role) and ans-03e, which took main's four
    figure/palette/test files and undid ans-03d.
  - Re-review of 0956938: still only his 7 files vs main; the palette/figure/test files equal main.
    The merge result eb97867 passes 8/8.
- **Main 3e6691b: 8/8 test files OK** (test_figures green for the first time since 10ad43c).
  starter/ diff vs 0caf77d is empty.
- **Correction to 11g:** there are 8 test files, not 9. Read "8/9" as 7/8 and "7/8" as 6/7.
- Open for Omar: keep the "ablation" wording or adopt Ans's "supplementary" role. Ans's N6 (draw
  `ddqn_g099` in Fig. 1a?). N1–N3 and N5 are still open.

## step11i — scripts/analyze_conditions.py (pre-registered verdicts -> criteria.csv) (2026-12-02 ~22:40)

- **Omar's answers to 11h:** (1) Ans restores his "supplementary" palette role (dashed, WarmGrey, marker x,
  test regex) in ans-04; no palette edits by us. (2) N6: `ddqn_g099` goes into Fig. 1a next to `ddqn` in
  ans-04. N1–N3 and N5 were answered to Ans directly.
- **Abdou:** no new push on GitHub (abdou/lambda-sweep ffc526a, abdou/analysis 0efdb4a, no PR). No
  `analyze_conditions*` on any branch. Inputs on main are complete except var_lnplace and ddqn_g099 (pending).
- **Handoff vs file:** §b is Variation 1 (pqn vs pqn_lambda0), not the LN ablation. Its (b) is
  S̄ diff > max(spread), computed from the data. 0.0599 is that value for pqn vs pqn_noln. The file was
  implemented.
- **PR #10 merged, 57b40e3** (review requested from AbdouBRGit).
  - 13 rows: ablation_ln (08a, f3a7998), §b, §c f for ln_dense and ln_conv, §c 08a for ln_dense, §f × 5,
    §g × 2, §k (descriptive).
  - S = `analyse_cand5m.facts`, imported. Pending conditions give "data pending"; runs under 5M give
    no verdict (§i).
  - tests/test_analyze_conditions.py → ANALYZE_CONDITIONS_TESTS_OK (5 cases, plus a negative check on the
    inclusive f bounds). 9/9 test files on the merge result, whose tree equals main's.
- **Dry run (not official; no criteria.csv committed):** LN-on > LN-off; λ 0.65 > λ 0; 0.65 beats
  λ = 0, 0.35, 0.9 and 1; λ = 0.5: no difference; E = 2 and E = 4 vs E = 8: no difference (both have
  (a) but not (b)). §c and §k: data pending. pqn and E = 2 S equal step 08a.
- **Against Abdou:** our script on his KW61144 λ data gives all 15 S values exactly equal to his
  lambda_sweep_scores.csv, and the same 4 verdicts. Replication minus official seed means: +0.039 (0.35),
  −0.003 (0.5), −0.093 (0.9), −0.078 (1).
- **Preview against predictions (§g):** "E=8 beats E=2" not supported, and the E ordering does not hold.
  It goes into Claims vs. reality after 12b.

## step12a — submission fixed (§a), held-out 2-1 once, merge round 4 (2026-12-02 ~22:50 – 12-03 ~01:30)

- **Ablation rows (Omar):** both rules are reported. `ablation_ln` = bd48de8 (1-1 clear share, committed
  before every 5M run; primary for §5). `ablation_ln_S` = f3a7998 (S; amended 4 min after the first run
  started, before any result). New `metric` column. Both say LN-on > LN-off (clear share +0.129, S +0.403).
  analyze_conditions.py now reads and writes UTF-8 explicitly (Ans N7, reproduced first).
- **var_lnplace exported** (12 files + 6 summaries, 5,000,192 steps each). S: ln_dense 1.0887 / 1.0920 /
  1.1915, ln_conv 0.8817 / 0.8368 / 0.8796 (Selim's replication within −0.03…+0.14 per seed). Dry run:
  §c dense f = 0.651 (partial; predicted ≥ 0.75, not met), conv f = 0.010 (does not deliver; met).
- **submission/agent.py** takes every architecture field from the checkpoint; 33 PQN finals give exactly
  the training network's Q; a wrong placement fails to load. **Rule §a → pqn seed 1** (S 1.2826);
  submission/final.pt sha256 f5ff00a5…, 5.68 MB. PR #11 → **SUBMISSION FIXED AT 920b0df**.
- **Held-out 2-1 (we ran it, per Omar's rule change):** 150 checkpoints × K = 10 + random. Attempt 1 was
  aborted (8 workers oversubscribed 8 CPUs: load 63, ~2 steps/s). Omar declared attempt 2 official before any
  number was seen. Attempt 2 (1 thread per worker) took 11.6 min. Attempt 1's 6 finished tasks equal attempt 2
  on 60/60 episodes. Completion 0 everywhere. Finals' max_x: pqn 499.8 / 1007.8 / 1008.7, ddqn 586.0 / 456.5 /
  435.0, random 446.7. verify.py: 2 stages, score 40050. Reported only. PR #12 → 99b6e10.
- **Merge round:** #8 merged (1df992c). #9 tested 11/11 but GitHub reports a criss-cross conflict; commented
  (Ans: merge main). Abdou's and Muhammet's replications moved into results/replication/{abdou,muhammet}/
  with their commits cherry-picked (PR #13 → 74bd10a, PR #14 → bd66e26).
- **Open:** submission/pqn_net.py is missing for a self-contained hand-in; ddqn_g099 still running
  (~3.0–3.2M steps at 01:15).

## step12b — submission package, #9, held-out label fix, run hardware, diagnostics (2026-12-03, ~04:10)

- **GitHub sweep since 12a (01:18).** Nothing new: no pushes, no new PRs, comments, reviews or issues. The last
  event is #15 merged at 01:18. #9's head was still dad7f5f. There is no comment from Abdou on #10.
- **Submission package.**
  - `submission/pqn_net.py` is a byte-identical copy of `src/pqn_net.py`.
  - `tests/test_submission_package.py` fails if the two copies ever differ (checked by appending a line).
  - Interface check in a clean folder (starter files + `submission/` only, `PYTHONPATH` unset):
    - every module was imported from that folder; no other import was needed;
    - `load_policy('final.pt')` gave 8 actions, and `act(zeros)` gave 6;
    - a 100-step 1-1 episode returned 1124.0, at x_pos 1184.
  - `verify.py` was not re-run.
- **#9 (Ans).** Branch `omar/merge-ans-final-figures` = main + `git merge origin/ans/final-figures`
  (merge commit; Ans's commits kept).
  - 11/11 test files pass on that merge result (9684894).
  - PR #16 was merged with `--match-head-commit` → 49b52f9.
  - Comment on #9 linking #16. GitHub then shows #9 itself as MERGED (its head is in main), so there was
    nothing to close. `ans/final-figures` was not touched.
- **Held-out label fix.**
  - `scripts/summarize_heldout.py` now takes `checkpoint_env_steps` for `final.pt` from the run's
    `summary.json`. It fails if that file is missing.
  - `summary.csv` was regenerated from the unchanged `heldout_2-1.csv` (same sha256). No episode was
    re-run.
  - 30 rows changed (the final.pt rows of 10 conditions × 3 seeds), only in `checkpoint_env_steps`:
    5,000,000 → 5,000,192.
  - pqn and ddqn were evaluated on `step_*.pt` files, whose counts were already right.
- **`results/run_hardware.csv`.** 36 official runs (all but ddqn_g099). The GPU comes from `sacct`'s
  AllocTRES; all 36 ran on V100s.
  - Table 3 row 1: PQN/DDQN ratio of seed-mean speeds is 963.4 / 126.8 = **7.60**.
  - Extremes: slowest pqn / fastest ddqn = 864.4 / 130.6 = 6.62; fastest pqn / slowest ddqn =
    1029.6 / 124.4 = 8.28.
  - Same GPU type for both, but PQN tasks had 12 CPUs (16 envs) and DDQN 4 CPUs (1 env).
- **`results/analysis/diagnostics.csv`** (`scripts/build_diagnostics.py` + test), 207 rows.
  - Training-log metrics for all 11 PQN conditions: max |Q| raw, median gradient norm and median raw TD
    loss over the last 500k steps, and non-finite updates (0 in all 33 runs).
  - Checkpoint metrics for pqn, pqn_noln, ln_dense, ln_conv and ddqn: per-layer pre-LN activation norms
    (Selim's `measure_network`) and max |Q| (raw units) on one fixed batch.
  - The batch: 256 frames from a uniform random policy (`default_rng(0)`), 128 on 1-1 and 128 on 1-2,
    `one_stage=True`, every 8th frame kept; sha256 2b03063b….
  - Step 12c regenerates the file with ddqn_g099.
- **ddqn_g099 (56941287) at 04:03.** All 3 tasks RUNNING, at 4.49M / 4.39M / 4.08M env steps. ETA about
  05:10 / 05:25 / 06:10. Not exported.

## step12c — ddqn_g099 in, data freeze, first full report draft (2026-12-03)

- **ddqn_g099 (56941287).** 3/3 tasks COMPLETED 0:0 (ended 05:09 / 05:20 / 06:10). Each: final.pt, 5,000,000 env steps,
  γ 0.99 in the saved config, 0 guard events, no non-finite value in episodes.csv. Seed 2 recorded git_commit df0ce2f,
  seeds 0-1 b500e9a; the diff between them touches no src/, starter/ or training script.
  - Export: `scripts/export_data.py`'s unchanged `export()` with EXPERIMENTS set to ('ddqn_g099',) at runtime (the tuple
    does not list it; scripts/ was outside the step's files). Round trip byte-identical. summary.json committed like
    every other run (Omar approved).
- **Held-out 2-1 for ddqn_g099, once** (§k with §d/§j): final.pt only, K = 10, same no-ops, 1 thread per worker,
  3 workers; `eval_heldout.py` functions unchanged, ddqn_g099 registered as ('ddqn_g099', 'final') at runtime.
  - Every episode: max_x 40-41, 2,005 steps (the game timer; no stall kill on the evaluation env), 0 completions.
    Below the random policy (446.7). Supplementary, never used to choose anything.
  - summary.csv regenerated from both per-episode files with a new last column `role` (main / supplementary); the
    151 earlier rows are unchanged. heldout_2-1.csv unchanged (same sha256).
- **criteria.csv (official).** Every row equals the 11i/12a dry runs; new row suppl_ddqn_g099: S 0.7278
  (0.6967-0.7866) vs PQN 1.2646. §k prediction (PQN > ddqn_g099) held. DDQN at γ 0.99 is below DDQN at γ 0.9 (0.8046).
- **diagnostics.csv / run_hardware.csv**: ddqn_g099 rows added (222 / 39 rows); old rows unchanged; batch sha256 same.
- **Fig. 1b** (Omar approved, outside the file list): held-out 2-1 max_x vs checkpoint env steps from summary.csv,
  seed mean with min-max band, final-only conditions as points, random policy line; test added. No "data pending" left.
  Figure text checked with ghostscript (pdftotext is not installed): paper names only.
- **GitHub sweep before the freeze.** No PR or branch changed since 12b (04:03). Branches ahead of main: abdou/analysis,
  abdou/lambda-sweep, selim/ln-placement, all from Dec 2 morning, all superseded by the replication PRs (#6, #13, #14);
  not merged. No issues; nothing asked for a decision.
- **DATA FREEZE AT 83384c96320398a0591bb2be61240094a8ecbee7** (PR #18). 13/13 test files on the merge result.
- **First full draft** (all sections; owners revise their own): report/sections/*.tex, tables, main.tex,
  report/references.bib (only the eight works of the prompt + 5 lecture entries; refs.bib no longer used).
  - Claims table: Ans's rows kept; rows "gradient clipping" and "reward clipping" dropped (evidence not in the freeze
    files / claim only in the authors' code, which the reference list cannot cite).
  - 8 pages before the references (9 with them); lint 0 problems; compiled PDF in report/draft/report_draft_v1.pdf.

## step12d — draft cleanup before the team revises (2026-12-03)

No data change: the data freeze 83384c9 stays the only number source.
- **Lectures** (Omar): no guessed titles; each entry is "Lecture N", note "CS224 Reinforcement Learning, KAUST, Fall
  2026". Lectures 16-20 are now five entries, cited together for PPO.
- **Theorem wording** (docs/checks/theorem_wording.md, from docs/papers/PQN.pdf, which is git-ignored): v1 of Sec. 1
  claimed more than the paper. Theorem 1 is a convergence result under a negative-definite TD Jacobian; the
  off-policy/nonlinear split comes after it. Theorem 2's ℓ2 term is on w and M, and it gives a finite width k′. Sec. 1
  rewritten on these points only; the assumptions we break (no ℓ2, constant step size, ReLU, narrow network) named.
- **refs.bib removed.** ddqn_g099 added to the condition lists of export_data.py, eval_heldout.py and
  build_diagnostics.py (tests/test_ddqn_g099_lists.py). Regenerated with the scripts as committed: all 104 exported
  .csv.gz byte-identical to the freeze (ddqn_g099 included); diagnostics.csv and run_hardware.csv byte-identical
  (same sha256); eval_heldout resolves the same 39 (condition, seed) checkpoint sets as the frozen per-episode files,
  ddqn_g099 -> final.pt only. No 2-1 episode was run. Note: the random task moves from array index 36 to 39, while
  slurm/eval_heldout.sbatch still says --array=0-36 (not changed: outside this step's files; never to be rerun).
- **Held-out table**: pre-registered mean ± std only; min-max dropped; the Note points to Fig. 1b.
- **Authors' code** cited (@misc gallici2025code, github.com/mttga/purejaxql) for LayerNorm placement and reward
  clipping to [-1, 1]; Table 1 has a reward row (clipping vs. our 1/15 scaling, with the reason).
- **Stuck at the start** (max_x <= 50, from the per-episode files): all-or-nothing per checkpoint. Final checkpoints
  with 10/10: ddqn_g099 seeds 0, 1, 2; pqn_lambda035 seed 1; pqn_lambda050 seed 1; pqn_ln_dense seed 1. All other
  final checkpoints 0/10 (pqn, ddqn: 0/30). One sentence in Sec. 4.
- **Pages**: Sec. 4 and 5 cut; body 7.77 pages before the references (was 8.00). Measured by \posmark entries in the
  .aux file (main.tex), reported by scripts/lint_report.py.
- **Lint committed** (scripts/lint_report.py + tests/test_lint_report.py): 0 .tex problems, 0 build/PDF problems.

## step12e — tooling for tonight's merges and Friday's audit (2026-12-03)

No prose change and no data change; the compiled PDF's text is byte-identical to draft v2.
- **scripts/audit_numbers.py**: every number in report/ (main.tex, sections, tables) against the value its
  `% src:` comment cites, read from the file at a git revision, compared after the text's rounding. The 107 `% src:`
  comments were rewritten into a format the script can follow (csv/json references with filters, regexes, `=`
  expressions, `given` for paper values). Draft: 342 OK, 21 GIVEN (paper values and design constants, to check by
  hand), 0 FAIL; 20 notes.
- **scripts/check_report_pr.py**: per PR, on the `git merge-tree` result: (a) only the author's files, (b) audit
  passes and no number lost, (c) word cap, (d) lint after a build, (e) <= 8 pages. Tested on a fake local branch
  (one word in 04_results by Muhammet: all PASS, 7.77 pages) and on fake commits (wrong owner, changed number, over
  the cap: each FAIL).
- **PR #21 (Ans, Sec. 6 and 7.3)**, checked against main without merging: no number lost, 314/316 and 155/156
  words, lint 0, 7.77 pages. Its (b) fails only on main's old comment format. After this step merges, it conflicts
  in its 3 files (Ans rewrote lines whose comments this step rewrote); resolution: Ans's prose + this step's comment.
- **Hygiene**: slurm/eval_heldout.sbatch --array=0-39 with a "frozen, do not rerun" comment; build_diagnostics.py
  docstring lists ddqn_g099.

## step13a — 12e verified, member PRs merged, compliance checks, draft v3 (2026-12-03, ~22:00–)

New allocation 57046920 (cn504-15, ends 2026-12-05 21:49). Everything pushed before 56786990 ended is on origin;
nothing lost (the only local-only commit is the old scratch merge `scratch-pr3-merge`).
- **12e was complete**: status, both scripts, both tests (15/15 test files), eval_heldout --array=0-39, diagnostics
  docstring. Audit 342 OK / 21 GIVEN / 0 FAIL.
- **Checker test fixed (PR #26)**: tests/test_check_report_pr.py edited the fixed phrase "Both agents trained from
  scratch", which #24 rewords, so the test failed on #24's merge result. It now picks a word that occurs once in
  04_results. Test change only.
- **Member PRs**, one at a time, checker rerun after each merge, tests on each merge result (15/15):
  #24 Muhammet (375/393 words, 7.77 p) merged; #21 Ans (no conflict left: GitHub merged cleanly; 313/316,
  155/156) merged; #23 Selim (7.86 p; 09_limitations exactly at its cap 169) merged. #25 Abdou: (d) lint FAIL only
  (07a_lambda l.5 "Ch.~12" without % src after a sentence split); exact one-line fix commented and verified on a
  local copy (then SAFE TO MERGE, 7.86 p); not merged. No member pushed outside a PR or edited another's file.
- **Lecture citations** (Omar's mapping from the lecture PDFs): Q-learning L10, deadly triad L11, DQN L14, Double DQN
  L14 + L15, PPO epochs L19 (was "16-20"); bib note "Lecture notes, CS224 Introduction to Reinforcement Learning,
  KAUST, Fall 2026"; uncited L16-18, L20 removed. PDF text vs. main: only citation labels and reference entries.
- **Compliance** (docs/checks/): handout all PASS except the repo being **private** (the TA needs access); README
  gained the report-reproduction and retraining commands (fresh-clone check: criteria.csv, run_hardware.csv and
  Figs. 1-3 identical; summary.csv only via the 12c call, now in the README). Theory: deadly triad as run (Sec. 1)
  and 5,000,192 vs 5,000,000 (Sec. 3) are missing; held-out wording in Sec. 4 partial ("repeated evaluation"
  unexplained); no-importance-sampling not stated (7a); 4 nits. All are prose: listed for Omar, not edited.
- **Draft v3**: 7.84 pages before the references, audit 0 FAIL, lint 0/0.

## step13b — theory fixes, Abdou's PR, the 21 GIVEN numbers, reproducible held-out summary, draft v4 (2026-12-03, ~23:05–)

- **Abdou's push** (172c5a7, 22:18, on PR #25's branch, his files only): restored the `% src` comment on 07a l.5
  himself. Merged through #28 (branch omar/merge-abdou-25, his commits kept), plus one commit of ours: 7a opens in
  the handout form, "We changed λ because we observed that PQN's 0.65 was tuned only on Atari (Sec. 5.5), …". The
  paper's λ sweep is Atari-10 only (Fig. 6c), and its other domains use 0.5 / 0.85 / 0.5. Omar's suggested "one of
  its most important choices" was not used: the paper says "an important design choice". Checker (a)-(e) PASS,
  200/207 words; tests 15/15 on the merge result. #25 closed as merged.
- **Theory fixes** (Omar approved, all sections): deadly triad as run, Peng/Kozuno (condition quoted from the arXiv
  abstract; it does not mention importance sampling, so the "no IS" half rests on Eq. 2 and Peng and Williams),
  5,000,192 vs 5,000,000 in Sec. 3, held-out run once / deterministic / rule-fixed submission in Sec. 4, and 3 nits
  (Sec. 5's was already gone). Sec. 4 was shortened to its 393-word cap. List: docs/checks/report_changes_13b.md.
- **21 GIVEN**: all VERIFIED against PQN.pdf (Table 5 p. 42, abstract p. 1, Sec. 5.5 p. 11), the authors' yaml
  (l.22 reward_clip), starter/train.py, prereg and the data. Nuance: envpool may implement reward_clip as sign(r);
  no number is affected.
- **summarize_heldout.py**: defaults to both per-episode files, adds `role`, and reads summary.json from the repo's
  runs/ before the recorded Ibex path. On a fresh clone the plain command is byte-identical to the committed
  summary.csv (strace: no file under the Ibex checkout opened). Figures: byte-identical except the matplotlib
  CreationDate (make_figures.py not in this step's files).
- **Public readiness**: no secrets, keys, student IDs or phones in any commit; CLAUDE.md and docs/tasks/ never
  committed; no paper PDFs. Open: 1 commit authored with a personal email (known since 08d); Ibex username in 113
  files.
- **Draft v4**: 7.99 pages before the references (Sec. 9 ends at the foot of p. 8), audit 348 OK / 21 GIVEN / 0
  FAIL, lint 0/0.

## step14 — status-report rule, figure determinism, environment check, ready-made cuts (2026-12-04)

- **Status reports**: docs/status/step13a.md and step13b.md were on main with every field; the `Commit:` line
  (optional in the file) is now added (1590442, e99881c). In the chat, 13a and 13b had ended with a summary instead of
  the full report; both are now printed in full, and the rule is saved to memory.
- **Figures**: make_figures.py saves PDFs with `metadata={'CreationDate': None}`. Two builds -> byte-identical
  (new test_pdfs_deterministic, also asserts no /CreationDate). Regenerated figures vs. the committed ones: text
  (gs txtwrite) and pixels (150 dpi) identical, 40 bytes smaller (the removed date line). Report rebuilt: text and
  pixels identical to v4 on all 9 pages; 7.99 pages before the references; draft v4 PDF replaced (new figure bytes).
  `pdftotext` is not installed on Ibex; Ghostscript was used.
- **Environment**: `uv pip freeze` of the shared venv == requirements.lock.txt (47 packages, no difference). The venv
  has no pip (uv-built).
- **Cuts** (docs/checks/candidate_cuts.md, not applied): measured by building each. Page 8 holds only text, so only
  page-8 cuts move the body end (−0.02 p per line; A1 + A2 + A3 -> 7.93). Cuts before page 8 shorten their section
  but the floats absorb the space (0.00 p even all together).
- **verify.py**: plays from 1-1 through later stages until game over or 8-4, so it can enter 2-1. It ran once (12a
  part B4, after SUBMISSION FIXED at 920b0df), cleared 2 stages (1-1, 1-2), and never reached 2-1.

## step15 — integration of Ans's Sec. 6 and Omar's edits, minimal design, grayscale-safe figures (2026-12-04) — STOPPED at 8.04 pages

- **#31 (Ans, Sec. 6 + Table 4) merged first** (d42bd00): checker PASS (7.99 p), tests 15/15 on the merge result.
- **Omar's text replacements** applied; four targets were reworded by #31, so their intent was applied (Omar's
  version wins). Paper locators checked in PQN.pdf (Baird p. 9; ℓ2 p. 7; updates p. 9; vectorized p. 1, 4).
- **Sec. 8**: the team's equal-contribution text. Checked against git: "λ-return tests" for Abdou does not match
  (written by Omar, f2dc274); reported to Omar, not changed.
- **Design**: black text, hidelinks, claim box as a black frame. **Figures**: one color + line style + marker per
  condition, full legend names, units, hatched bars; new test that no two curves in a panel share a style or marker.
- **References**: 4 entries got verified DOI/volume/pages; 5 lecture entries unverifiable (course notes).
- **Pages**: 8.25 -> 8.09 (Sec. 8 as one paragraph) -> 8.04 (A1-A3) -> 8.04 (Fig. 3 −10%, reverted). Item 9 says stop:
  no v5, no PR, no merge. Measured option O1 (Sec. 8 lead-in form) gives 7.95. Waiting for Omar.

## step15b — Omar's answers applied; draft v5 (2026-12-04)

- O1 in Sec. 8; Abdou's line without "λ-return tests" (independent sweep runs, their analysis and verdicts); Sec. 6
  "Four empirical findings", "also" removed from the speed paragraph; AI sentence "… can explain all of it".
- All five Sec. 8 lines on one printed line (plain `Sec.~\ref`, "PQN learner" added to Omar's line).
- Lecture entries VERIFIED (local lecture PDFs); Sutton and Barto VERIFIED (Omar).
- Body 7.93 pages; audit 0 FAIL; lint 0/0; draft v5 saved.
- **Stopped before the PR:** test_check_report_pr fails (c) words on HEAD. The step-15 replacements put Sec. 4 at
  398/393, Sec. 5 at 276/272 and Sec. 7.2 at 350/348. Raising the caps was blocked by the permission system
  (a guard change), so the choice goes to Omar: raise the caps, or shorten the replacement sentences.

## step16a — v5 merged (#32), code cleaned for the public repo, final text pass, draft v6 (2026-12-04)

- Caps raised with Omar's OK; Abderrahmene Ben Romdhane; v5 merged (91e00b5).
- Comments and docstrings cleaned in submission/, src/, scripts/, tests/ (47 files). Proof: AST with docstrings
  removed identical for 53/53 files; Q-values bit-identical (torch.equal) for 39 finals; pqn_net copies identical;
  clean-folder load + act + 100 steps OK. Only visible change: --help text of three scripts that print __doc__.
- README reordered for the public repo. Repo public: HTTP 200, clone without credentials OK.
- Report: 4 term fixes, DDQN defined once; no AI-tell words found. 7.93 pages; audit 0 FAIL; lint 0. Draft v6.

## step16b — freeze and submission files (2026-12-04, 22:53-)

- muhammet/changing-lambda (25b930e) NOT merged: it changes src/pqn.py, train_pqn.py, export_data.py and adds
  results outside results/exploratory/ (data freeze). Kept for step 16c; one Sec. 9 sentence, no numbers.
- Title block: five names in Omar's order, course line, repo URL in the title block (abstract footnote removed);
  pdftitle/pdfauthor set.
- Final file report/CS224_PQN_Mario_Report.pdf: 7.95 body pages, 9 PDF pages, sha256 c4731c29…02dd.
  Tests 15/15; audit 0 FAIL; lint 0. Tag v1.0-submission on the merge commit.
## Mario λ decay experiment (2026-12-04)

Train PQN from scratch for 5M environment steps per seed with the `pqn_mario` config and seed IDs
0–2. Choose λ at the start of each rollout. Each schedule starts at 1, reaches 0 at 4.5M steps,
and spends about 500k steps using one-step targets.

| Schedule | Tasks | λ over training |
|---|---|---|
| Staged | 0–2 | Linear to 0.65 by 300k, hold through 4M, then linear to zero by 4.5M |
| Linear | 3–5 | Constant-rate decay from 1 to 0 over 4.5M |
| Cosine | 6–8 | Slow near each endpoint, quickest near the 2.25M midpoint |

**Prediction.** Staged is the first arm to run. Fixed λ of 0.65, 0 and 1 averaged 1.2646, 0.8676 and
0.5167 stages cleared per episode, respectively, over the last 500k steps across the three seeds
in the completed Ibex runs. We expect the staged schedule to beat both extremes. It reaches the
strongest fixed setting as epsilon reaches 0.05 at 300k, stays there for most training, and tests
whether one-step bootstrapping can sustain progress late in the run.

**Comparison.** The primary comparator is fixed λ = 0.65. Use S from `docs/preregistration.md`
(mean stages cleared per episode in the last 500k steps), paired by training seed. Apply the same
two-sided criterion as the fixed-λ sweep. The winning setting must score higher in all three seed
pairs, and the difference in means must exceed the larger within-setting seed spread. A decline
across the last 500k or a lower S in any staged seed weighs against switching from the baseline.
Report the training curves, TD loss, Q magnitudes and any non-finite stops alongside S.

**Submitted.** Ibex array **57140615** (tasks 0–2, one A100 per task, 3 h per task) was submitted
on 2026-12-04 at 17:44 Riyadh time from the committed checkout `8b2ceaa` in
`/ibex/user/annayem/pqn-lambda-decay.sFzZDY`. The CPU validation job **57140571** passed
`scripts/test_pqn.py` before submission. Training outputs go to
`runs/lambda_decay/57140615/staged/<seed>/` in that checkout.

**Queue adjustment (2026-12-04).** Reduced the pending array's host memory request from 64 to
16 GiB per task in place. The earlier 5M PQN runs peaked below 5 GiB in Slurm accounting, and
two A100 nodes had roughly 17 GiB of available memory when checked. Seed 0 started on an A100 at
18:12 Riyadh time and began logging updates.

**Result.** All three staged seeds completed at 21:25 Riyadh time on December 4. Their last-500k
scores were 0.9878, 1.0354 and 1.0175 stages cleared per episode, versus 1.2404, 1.2826 and 1.2706
for fixed λ = 0.65. The mean gap of 0.2510 exceeded the larger seed spread of 0.0476, satisfying
the registered criterion in favor of fixed λ = 0.65. Each run saved a final checkpoint and had
finite updates throughout.

## Mario λ ramp to 0.65 (2026-12-04)

Run each schedule from scratch on seeds 0–2 for 5M environment steps with the same Mario PQN
settings and the 2-1 training guard. Each schedule gets its own Slurm array with one active
seed at a time. Each task requests one GPU, 12 CPUs, 16 GiB of RAM and a 3 h limit.

- Linear and cosine start at λ = 1, reach 0.65 at 1M environment steps, and hold there through 5M.
- Normal starts at λ = 1 on the first rollout. Subsequent rollouts draw λ from a normal centered
  at 0.65, truncated symmetrically to [0.30, 1.00]. The standard deviation before truncation falls
  linearly from 0.25 to 0.02 by 1M steps and then stays at 0.02. The sampler has its own seeded
  random stream.

**Prediction.** Holding near 0.65 late in training should improve final stage clears over the
previous staged schedule, which reached zero at 4.5M. We expect the two deterministic schedules
to be closer to fixed λ = 0.65. The normal schedule tests whether small persistent variation
around 0.65 changes that result. A similar or lower final score would weigh against the prediction.

**Comparison.** Use the pre-registered last-500k measure of mean stages cleared per episode and
matched seeds for the fixed λ = 0.65 and previous staged comparisons. Report the share clearing
at least two stages alongside it. Check the logged λ values and non-finite stops for every run.

**Submitted.** Ibex arrays **57161535** (linear), **57161537** (cosine) and **57161538** (normal)
were submitted on 2026-12-04 Riyadh time. Each uses seeds 0–2 with a concurrency limit of one.
The submitted checkout is `728478e` in `/ibex/user/annayem/pqn-lambda-hold.nKUh85`.
CPU validation job **57161520** passed. The runs write to
`runs/lambda_hold/<array-job-id>/<schedule>/<seed>/` in that checkout.

**Analysis snapshots.** The chart sources in `results/` include the seed 0 and seed 1 TD-loss
comparisons, the staged versus fixed λ = 0.65 clearance curves, and the all-seed comparison with
live follow-up endpoints at 22:11 Riyadh time on December 4. The final score charts use completed runs.

## step16c — λ-schedule work merged, data freeze 2 (4c25b89), report v1.1 (2026-12-04, 23:03-)

- muhammet/changing-lambda merged (PR #35) after proofs: λ-returns bit-identical for constant λ, a short CPU run
  gives identical weights vs. v1.0-submission, exports byte-identical, submission/ unchanged, tests pass.
- INCLUDED: staged schedule (3/3 seeds, 5,000,192 steps, post hoc). NOT INCLUDED: linear/cosine/normal ramps to
  0.65 (still running), linear/cosine decay to 0 (never submitted). final.pt not verified (no read access).
- criteria.csv `posthoc_lambda_staged`: S 1.014 (0.988–1.035) vs. 1.265; 0.65 beats the staged schedule.
- Report: Sec. 7.1 paragraph, Table 3 row, Fig. 3a line; cuts listed in docs/checks/report_changes_16c.md; 8.00
  pages. Tag v1.1-submission; v1.0-submission unchanged.

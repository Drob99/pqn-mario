# Step 02b walkthrough: which paper can we afford, and at what step budget B?

## Big picture

We will train 15 runs: (baseline + method + ablation + 2 variations) × 3 seeds. Each run is one
1-GPU sbatch job with B env steps. Before choosing a paper and a B, we want to know how long the
whole set takes on Ibex.

The idea is simple:
1. **Speed of one run.** Time per env step = the sum of what happens per env step: stepping the
   emulator, choosing an action, learning. Every term is either measured (steps 01b and 02a) or
   built from measured times and the paper's schedule (how many updates of which batch size per
   env step).
2. **Hours per run** = B × time per env step.
3. **Makespan** (the wall time until all 15 runs finish) with P jobs at a time: the runs go in
   batches of P. Each batch waits in the queue (30 min, measured) and lasts as long as its slowest
   run.
4. **Largest B** whose makespan is at most 0.7 × H (H = 24, 48 or 72 h). The 30% margin covers
   reruns and analysis.

No GPU is needed: `cost_model.py` is arithmetic on result files, with numpy only.

## First: why the DDQN baseline runs at 155.8 steps/s (the step02a split, explained per call)

The step02a cProfile percentages add up to 114%, so we don't use them. The per-call times tell the
story instead, and the cost model only needs the measured total of **6.42 ms per env step**
(1 / 155.8).
- **Emulator: 3.12 ms per step.** That is the 1-env rate of the same node (320 steps/s, step01b),
  measured without any learning. cProfile's 3.1 ms per `env.step` call agrees.
- **Everything else: about 3.3 ms per step** (6.42 − 3.12): choosing the action and learning.
  So the run is about half emulator and half learning/acting.
- Why learning is that slow: `train.py` does one gradient step **per env step** (`learn_every = 1`)
  on a batch of 32. A batch-32 Adam update costs 1.61 ms on the GPU (step02a). On top of that come
  sampling the replay buffer on the CPU, copying the batch to the GPU, the target network's forward
  pass, and Python overhead. Action selection adds a GPU forward pass and a `.item()` that waits for
  the GPU (about 1.2 ms per call under cProfile).

The papers we compare against do far fewer, larger updates per env step, so the GPU stops being
the bottleneck. That is the main thing this step quantifies.

## `scripts/cost_model.py`, in reading order

- **`CostConfig`**: every number that comes from a paper, the authors' code, or our schedule.
  Each field's comment says where it comes from.
  - **PQN**, Table 5 (Atari): 128 envs × 32 steps = 4096 transitions per rollout, 2 epochs × 32
    minibatches, so minibatches of 128 and 64 gradient steps: 1 per 64 env steps. The Fig. 10
    caption says that when the number of envs changes, minibatches and epochs are adjusted to keep
    the batch size and the gradient-step count. At our 16 envs: 512 transitions, 2 × 4 minibatches
    of 128 = 8 steps.
  - **DRND**, Table 6: K = 4 epochs, N = 10 targets. Note: Table 6's M = 128 is the *number of
    environments*, not a minibatch size. The rollout length (256) and the minibatch count (4) come
    from the authors' `online/config.conf` (github.com/yk7333/DRND, commit e1ea983). At 16 envs:
    4096 samples per rollout, minibatches of 1024. Our batch-1024 timings apply directly.
  - **Explore-Go**: K = 0.4 × episode limit. That is the paper's ratio: K = 8 for a 20-step timeout,
    K = 200 for 525 (App. F). Mario has no timeout here (episodes end by death or stall kill), so we
    use the p95 random-play length, 341. That gives K = 136.
  - **Schedule**: 5 conditions × 3 seeds, 30 min queue wait, the 0.7 margin, and the sweep.
- **`load_measurements()`** reads the step01b/02a files and turns rates into **seconds per env
  step**. Seconds add up across parts; rates don't.
- **`pqn_breakdown()`**, per env step:
  - env time at 16 envs (1 / 2327);
  - acting: one Q forward on 16 observations per vector step, so ÷ 16. We only measured *updates*,
    so we use the batch-32 update time. An update includes a forward pass, so this is an upper
    bound, labelled as such.
  - learning: 8 updates of batch 128 per 512 env steps. PQN's λ-returns reuse the Q-values
    computed while acting (plus one forward per rollout for the last observation, ignored here).
- **`drnd_breakdown()`**, following Algorithm 1 (App. B) and the authors' `agents.py`:
  - env and acting as for PQN (one policy/value forward per vector step);
  - **intrinsic reward** (Alg. 1 lines 11–12; Eq. 10 uses the mean μ and second moment B2 over the
    N targets): all 10 targets and the predictor run on every sample. We compute it once per
    rollout in batches of 1024. The predictor doesn't change during the rollout, so the values are
    the same as computing it per step. The authors call it every vector step (see risks).
  - **learning** (Alg. 1 lines 21–24): per epoch, a PPO update and a predictor update (Eq. 3: the
    predictor regresses on the output of one randomly chosen target). The authors' code does both
    in one Adam step, but it runs *all* N targets again in every minibatch. We count 2 updates plus
    10 target forwards per sample, × K = 4.
- **`exploration_fraction()`**: Explore-Go's Algorithm 1 (App. H) draws k uniformly from
  {0, …, K} at the start of each episode and takes random actions for the first k steps. An episode
  can end (death or stall kill) before k, so the exploration steps per episode are E[min(k, L)],
  where L is the episode length.
  - We use the sum formula E[min(k, L)] = Σ_{t<k} P(L > t), with P(L > t) interpolated linearly
    between the measured percentiles (p0, p5, …, p100).
  - Result: 66.9 exploration steps out of 203 per episode, so **f = 0.33** of env steps are
    exploration. 4.8% of episodes end during exploration.
- **`explore_go_seconds()`**: the two accountings. An exploration step costs only the emulator
  (3.12 ms: random action, no storing, no learning). A learning step costs a full DDQN step
  (6.42 ms).
  - **Counted in B** (ours, same step budget for every condition): average cost
    f · 3.12 + (1 − f) · 6.42.
  - **Not counted** (the paper: B counts only learning steps): each learning step brings
    f / (1 − f) = 0.49 exploration steps along, so 6.42 + 0.49 · 3.12.
- **`makespan_h()`**: sort runs longest first, cut into batches of P, then sum
  (queue wait + longest run) over batches. Sorting longest first puts the slow runs together, which
  minimises the sum of the batch maxima.
- **`run_hours()`**: 3 DDQN baseline runs + 12 runs that cost like the method (we assume the
  ablation and variations cost the same).
- **`largest_budget()`**: the largest sweep value of B that fits, plus the exact B*. The makespan
  is linear in B, (number of batches × wait) + B × (sum of the batches' slowest seconds per step),
  so B* = (0.7 H − waits) / (hours per step).
- **`assumptions()`**: rows for the assumptions table, each with its source.
- **`baseline_share()`**: the fraction of the B-dependent makespan spent in batches that contain a
  baseline run. It tests the prediction.
- **`write_table()`** / `main()`: write `results/smoke/cost_table.md`. Everything below the heading
  "What dominates each paper's cost (hand-written)" is interpretation written by hand. The script
  keeps that section when it regenerates the tables.

## Results (`results/smoke/cost_table.md`)

| run type | ms / env step | steps/s | x DDQN |
|---|---|---|---|
| DDQN baseline (measured) | 6.418 | 156 | 1.00 |
| PQN | 0.558 | 1,792 | 11.50 |
| DRND | 0.649 | 1,540 | 9.88 |
| Explore-Go, counted in B | 5.332 | 188 | 1.20 |
| Explore-Go, not counted | 7.951 | 126 | 0.81 |

- **PQN and DRND are limited by the emulator** (66–77% of their time). Their own runs are cheap,
  so the 3 DDQN baseline runs take 71–92% of the makespan. Both afford B = 5M in 24 h and 10M in
  48 h, for every P.
- **Explore-Go is limited by DDQN's learning.** Its 12 runs dominate, and it affords only 1–2M in
  24 h.

How to check a cell by hand (PQN, P = 3, H = 24): 5 batches, so 2.5 h of queue waits.
0.7 × 24 − 2.5 = 14.3 h. One step of the baseline batch plus one step of each of the 4 PQN batches
takes (6.418 + 4 × 0.558) ms = 2.40 × 10⁻⁶ h, so B* = 14.3 / 2.40e-6 = 5.95M, as in the table.

## Risks in these numbers

- The acting cost is an upper bound (an update, not a forward pass). It is 15–18% of PQN and DRND.
- The DRND authors' code computes intrinsic rewards every vector step at batch 16. Copied
  literally, that adds up to 1.1 ms per env step (≈ 570 steps/s), still 3.7× DDQN.
- Explore-Go's f uses random-play episode lengths. A trained agent survives longer, so f would
  be smaller.
- 16 envs need 16 CPUs per job, the observed A100 cap. At P = 12 that is 192 CPUs at once, so the
  queue wait may exceed 30 min.

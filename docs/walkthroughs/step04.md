# Step 04 walkthrough: DRND's bonus on Mario frames (Part A, no RL)

## Big picture

DRND (Yang et al., ICML 2024) is an **exploration bonus**: an extra reward for visiting states the
agent hasn't seen much. It builds on RND.
- **RND:** a fixed, randomly initialised *target* network f̄ maps a frame to a 512-vector. A
  *predictor* f_θ is trained to reproduce it on the frames the agent visits. On familiar frames the
  predictor is accurate, so the error ‖f_θ(x) − f̄(x)‖² is small; on new frames it is large. That
  error is the bonus.
- **DRND's change** (§4.2): use N = 10 random targets. Each time x is visited, the predictor is
  trained towards **one target picked at random**, c(x) (Eq. 3).
  - With enough visits, the predictor learns their *mean* μ(x) (Eq. 4/5).
  - How close it has got, relative to the targets' spread, tells you roughly **how many times**
    x was visited. Lemma 4.3: y(x) = (f_θ² − μ²) / (B2 − μ²) estimates 1/n.

  This gives two bonus terms:
  - **b1 = ‖f_θ(x) − μ(x)‖²** (Eq. 6): RND-like, dominant early;
  - **b2 = sqrt((f_θ² − μ²) / (B2 − μ²))** (Eq. 9): the pseudo-count ≈ 1/sqrt(n), dominant later.

  The bonus is b = α b1 + (1 − α) b2 with α = 0.9 (Eq. 10, Table 6).

Part A asks only: on Mario frames, does the bonus fall with the visit count n, and does DRND track
n better than RND (§5.1, Fig. 4)? No policy is trained.

## What we took from the authors' code (paper silent)

From github.com/yk7333/DRND, `online/`, commit e1ea983 (the step 02b commit):

| question | answer | where |
|---|---|---|
| which frame | only the newest of the 4 stacked frames, 1 × 84 × 84 (ours 1 × 64 × 84) | `train.py` l.121, 150 |
| normalisation | per-pixel running mean/var; (x − mean)/std clipped to [−5, 5]; updated each rollout | `train.py` l.56, 160, 244; `utils.py` l.38–65 |
| output size | 512 | `model.py` l.204 |
| networks | 3 convs + LeakyReLU + Linear(512); predictor adds 2 more 512 layers; orthogonal init √2 | `model.py` l.168–215 |
| bonus as coded | \|f² − μ²\|, ratio clipped to [1e-6, 1], summed over the 512 dims; α default 0.95 (paper 0.9) | `agents.py` l.79, l.34 |
| predictor loss | MSE to one randomly chosen target per sample (and a 25% sample mask, not used here) | `agents.py` l.109–115 |
| bonus scale for RL | divided by the running std of the discounted intrinsic return (γ = 0.99) | `train.py` l.207–213 |
| extrinsic reward | clipped to [−1, 1]; advantages mixed ext × 2 + int × 1 | `train.py` l.196, 240; `config.conf` l.6, 27 |

## `src/drnd.py`

- `RunningMeanStd`: the authors' parallel mean/variance update. It merges a batch's mean and
  variance into the running ones, so no frames need to be stored.
- `normalise`: uint8 frames to normalised floats, clipped to [−5, 5]. That keeps the random
  networks' inputs on a fixed scale, so their outputs are not dominated by bright pixels.
- `embedding_net`: the authors' architecture. Conv sizes are computed for our 64 × 84 frames.
- `DRND`: N targets with `requires_grad_(False)` ("do not participate in training", §4.2), and one
  predictor.
  - `bonus()`: μ (Eq. 1), B2 (Eq. 2), b1 (Eq. 6), b2 (Eq. 9, written as the authors code it),
    b (Eq. 10).
    - With N = 1, B2 − μ² = 0, so b2 is undefined. We set it to 0, and with α = 1 the bonus is
      exactly RND's (§4.5). The script asserts this before running.
  - `loss()`: Eq. 3, with c(x) drawn from the N targets per sample.

## `scripts/bench_drnd.py`

1. **`collect_stream`**: 100k steps of the pretrained starter policy (`load_agent`), with 10%
   random actions, from 1-1, with the 2-1 guard on.
   - Each episode restarts at 1-1, so the start of 1-1 is visited constantly and later screens
     rarely. That gives visit counts that differ by orders of magnitude.
   - Each step is binned by (stage, x // 64), so one bin is a quarter of a screen width.
   - It keeps the newest frame and the extrinsic reward.
2. **`train_and_measure`**: the stream goes in visit order, in batches of 128 (like rollouts).
   - Per batch: update the normalisation, record the bonus the agent *would* receive (before
     training on it), then 4 epochs of Eq. 3 (K = 4, lr 1e-4, Table 6).
   - At 10k / 25k / 50k / 100k steps: for every bin seen so far, its visit count n, and its mean b,
     b1 and b2 over up to 32 of its frames.
   - The Spearman rank correlation between bin bonus and n. Spearman uses only the *order*, so it
     asks "do more-visited bins get smaller bonuses?" without assuming any particular curve.
     - We compute it as the Pearson correlation of average ranks (scipy isn't installed).
     - −1 is a perfect "more visits, less bonus".
3. DRND (N = 10, α = 0.9) and RND (N = 1, α = 1) are trained on **the same stream**, with the same
   predictor architecture and the same seed.
4. **`plot`**: log-log bonus vs n per checkpoint (DRND b, DRND b2, RND b), with c / sqrt(n)
   overlaid. c is fitted by least squares on the log scale, so the line shows the *slope* −1/2 that
   Lemma 4.3 predicts.
5. **`normalised_bonus`**: the authors' scaling, the bonus divided by the std of the discounted
   intrinsic return, used to compare the bonus with Mario's extrinsic reward.

## Results (`results/smoke/drnd_bonus.md`, `drnd_bonus_vs_n.png`)

- **The bonus does fall with n, for both.** Spearman goes from −0.35 to −0.47 (DRND) and from −0.37
  to −0.51 (RND) as training goes on. The scatter is large: bins hold many different frames.
- **b2 does not follow 1/sqrt(n).** It is almost the same, ~120 out of 512, in every bin; the slope
  is −0.02 where −0.5 was predicted.
  - Why: Lemma 4.3's argument (Eq. 4) needs the predictor to be the exact average of the targets
    sampled on the n visits of *one* state.
  - A neural predictor on Mario frames generalises across similar screens. So the gap between f_θ
    and μ reflects how well a *type* of screen is fitted, not how often one exact frame was seen.
- **DRND is not better than RND here.** It is slightly worse at every checkpoint, because its
  bonus is mostly 0.9 · b1 (RND-like), plus a flat b2.
- **Scale:** after the authors' normalisation, the bonus is ~0.02 per step, while Mario's dense
  extrinsic reward averages +3.5 (random play) to +10.5 (the pretrained policy). With the paper's
  coefficients the bonus would hardly matter. It could only matter locally, at stall points, with a
  much larger intrinsic coefficient.

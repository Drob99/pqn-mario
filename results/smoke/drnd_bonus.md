# DRND smoke test, Part A (step 04): bonus vs. visit count, DRND vs. RND

Generated data: `results/smoke/drnd_bonus.json`; plot: `drnd_bonus_vs_n.png`
(`scripts/bench_drnd.py`, CPU allocation 56786990, 12 min 19 s).

**Setup.**
- Stream: 100,000 steps of the pretrained starter policy with 10% random actions, from 1-1, with the
  2-1 guard on. It reaches 1-1, 1-2 and 1-3.
- Binning: 111 bins of (stage, x // 64). Visit counts n range from 1 to 2,332 (median 983).
- Training: the predictor learns online in visit order, in batches of 128, 4 epochs, lr 1e-4.
- Compared: DRND (N = 10, α = 0.9) and RND (N = 1, α = 1), same stream, same predictor.

| checkpoint (env steps) | 10k | 25k | 50k | 100k |
|---|---|---|---|---|
| Spearman(b, n), DRND | −0.35 | −0.37 | −0.45 | −0.47 |
| Spearman(b1, n), DRND | −0.35 | −0.37 | −0.44 | −0.45 |
| Spearman(b2, n), DRND | −0.16 | −0.06 | −0.11 | −0.13 |
| Spearman(b, n), RND | −0.37 | −0.41 | −0.50 | −0.51 |

At 100k, log-log slope of bin bonus vs n (Lemma 4.3 predicts −0.5 for b2):

| term | all bins | n ≥ 100 |
|---|---|---|
| DRND b | −0.16 | −0.20 |
| DRND b1 | −0.20 | −0.32 |
| DRND b2 | −0.00 | −0.02 |
| RND b | −0.20 | −0.42 |

- DRND b2 is nearly constant across bins: ~100–135, out of a maximum of 512 (one per output dim).
- At 100k the bonus is dominated by b1: 0.9 · mean b1 = 28 vs 0.1 · mean b2 = 12.

## Answers (hand-written)

**Does the bonus shrink on often-visited bins and stay high on rare ones?**
- Yes, moderately, for both DRND and RND. The correlation with n is negative at every checkpoint
  and strengthens with training (DRND −0.35 → −0.47, RND −0.37 → −0.51).
- But the scatter is large. Bins with the same n differ by 10x in bonus: frames within a bin differ
  (enemies, scrolling), and the networks generalise between similar screens.

**Does b2 track 1/sqrt(n) (Lemma 4.3)?** **No, not even for large n.**
- b2's slope is −0.02 for n ≥ 100, against the predicted −0.5. Its rank correlation with n is −0.06
  to −0.16.
- Lemma 4.3 assumes the predictor equals the exact average of the targets drawn on the n visits of
  *the same* x (Eq. 4).
  - Here x is a continuous frame and a "bin" holds many distinct frames.
  - The predictor generalises across frames, so f_θ(x) − μ(x) is driven by fitting error, not by the
    count of one exact state.
- This is the setting of the paper's online Atari experiments too. The paper's 1/sqrt(n) evidence
  (§4.4 Table 1–2, §5.1 Fig. 4) comes from one-hot toy data, where states are exact and distinct.

**Is DRND's correlation with n stronger than RND's (§5.1, Fig. 4)?** **No.** RND's is *slightly
stronger* at every checkpoint (by 0.02–0.05). DRND's bonus is mostly 0.9 · b1, which behaves like
RND's but measured against the targets' mean. Its b2 part is flat, so it adds little except noise.

**Could exploration matter at all here (step-01 reward statistics)?**
- Mario's extrinsic reward is dense:
  - random play (step 01): mean +3.5 per step, max +12, plus +500 per stage;
  - in this stream: mean +10.5, std 20.1.
- The bonus, normalised as the authors do (divided by the std of the discounted intrinsic return),
  averages 0.019 per step for DRND (p95 0.045) and 0.011 for RND.
  - In the authors' Atari setup, the extrinsic reward is clipped to [−1, 1] and weighted 2x. Even
    against a clipped ±1 reward, the bonus is ~1–2% of a typical extrinsic step.
  - Against our unclipped reward (mean 10.5) it is ~0.2%.
- So with the paper's coefficients the bonus would barely change the learning signal. Mario already
  pays for moving right.
- Where exploration *could* matter is local: at obstacles where the agent stalls (the stall kill)
  and at rare screens later in a stage. That needs a much larger intrinsic coefficient or reward
  scaling, which is a design choice, not something the paper's settings give us.

**Caveats.**
- This is a smoke test: one seed, 100k steps.
- The predictor is trained only on the stream, not inside PPO.
- Bins are coarse (64 px).
- The authors' 25% predictor-update mask is not used.
- n = 1 occurs in a single bin.

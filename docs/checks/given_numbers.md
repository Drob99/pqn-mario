# The 21 GIVEN numbers (step 13b)

`scripts/audit_numbers.py` checks every report number against a file. These 21 come from a source that no script
can read: the paper, the authors' code, the starter code or a design constant. Each was checked by hand against
its source on 2026-12-03. The paper is `docs/papers/PQN.pdf` (ICLR 2025). Page numbers are PDF pages; the text was
extracted with `gs -sDEVICE=txtwrite`.

**Result: 20 VERIFIED, 1 VERIFIED with a nuance (rows 1–2 and 20–21: what envpool does with `reward_clip`); no
number is wrong, so none was changed.**

| # | Where | Sentence (short) | Number | Source | Check | Verdict |
|---|---|---|---|---|---|---|
| 1 | Sec. 3, l.21 | "The authors' code clips rewards to $[-1, 1]$" | −1 | Authors' code, `purejaxql/config/alg/pqn_atari.yaml` l.22: `reward_clip: True # reward into -1, 1` | Fetched from github.com/mttga/purejaxql (main). `pqn_atari.py` passes `ENV_KWARGS` unchanged to `envpool.make`; it has no clipping code of its own | VERIFIED (nuance, see below) |
| 2 | Sec. 3, l.21 | same | 1 | same | same | VERIFIED (nuance) |
| 3 | Sec. 3, l.25 | "with 16 environments instead of 128" | 128 | Paper App. E, Table 5 (PDF p. 42): `NUM_ENVs 128` | read | VERIFIED |
| 4 | Sec. 4, l.26 | "All 30 episodes of DDQN with γ = 0.99 stopped at $x \le 50$" | 50 | Design constant: the threshold this sentence defines | Data: `ddqn_g099` final checkpoints, 30/30 episodes with max_x ≤ 50; `pqn` and `ddqn` finals, 0 such episodes (`results/heldout/heldout_2-1*.csv`) | VERIFIED |
| 5 | Sec. 4, l.35 | "DDQN ran 1 [environment] on 4 cores" | 1 | Starter: `starter/train.py` l.45, `train_agent` builds one `make_env(...)` | read | VERIFIED |
| 6 | Sec. 4, l.39 | "Seed 1 had $S = 1.28$" | 1 | `docs/preregistration.md` §a: the rule selects seed 1 (S 1.2404 / 1.2826 / 1.2706) | `sha256(submission/final.pt) = sha256(runs/cand5m_pqn/ln_on/1/checkpoints/final.pt) = f5ff00a5…` | VERIFIED |
| 7 | Sec. 7b, l.6 | "completing a $2 \times 2$ design" | 2 | Design: LayerNorm on or off, on the conv layers and on the dense layer | 4 arms: `pqn` (both), `pqn_noln` (neither), `pqn_ln_dense`, `pqn_ln_conv` (`docs/conditions.md`) | VERIFIED |
| 8 | Sec. 7b, l.6 | same | 2 | same | same | VERIFIED |
| 9 | Table 4, l.18 | "Up to $50\times$ faster than DQN (abstract)" | 50 | Paper abstract (PDF p. 1): "can be up to 50x faster than traditional DQN" | read | VERIFIED |
| 10 | Table 4, l.20 | "against 1 environment on 4 cores for DDQN" | 1 | `starter/train.py` l.45 | as #5 | VERIFIED |
| 11 | Table 4, l.45 | "λ = 0.65 is best 'by a significant margin' (Sec. 5.5, Fig. 6c)" | 0.65 | Paper Sec. 5.5 (PDF p. 11): "a value of λ = 0.65 performs the best by a significant margin" | read | VERIFIED |
| 12 | Table 2, l.19 | "Submitted checkpoint (PQN, seed 1)" | 1 | as #6 | as #6 | VERIFIED |
| 13 | Table 2 note, l.24 | "standard deviation (ddof = 1)" | 1 | `docs/preregistration.md` §d: sample standard deviation | The audit's `std` aggregate is ddof = 1, and the table's ± values (294, 82, 1, 179) pass it | VERIFIED |
| 14 | Table 1, l.11 | Parallel environments: paper 128 | 128 | Paper Table 5 (PDF p. 42): `NUM_ENVs 128` | read | VERIFIED |
| 15 | Table 1, l.13 | Update epochs: paper 2 | 2 | Paper Table 5: `NUM_EPOCHS 2` | read | VERIFIED |
| 16 | Table 1, l.13 | "With $E = 2$, short pilot runs never cleared stage 1-1" | 2 | as #15 (the paper's value) | read | VERIFIED |
| 17 | Table 1, l.14 | Minibatches: paper 32 | 32 | Paper Table 5: `NUM_MINIBATCHES 32` | read | VERIFIED |
| 18 | Table 1, l.19 | ε schedule: paper $1 \to 0.001$ | 0.001 | Paper Table 5: `EPS_FINISH 0.001` | read | VERIFIED |
| 19 | Table 1, l.19 | "over 10%" | 10% | Paper Table 5: `EPS_DECAY 0.1`; the authors' yaml l.8 comments it as "ratio of total updates" | read | VERIFIED |
| 20 | Table 1, l.22 | Reward: paper "clipped to $[-1, 1]$" | −1 | as #1 | as #1 | VERIFIED (nuance) |
| 21 | Table 1, l.22 | same | 1 | as #1 | as #1 | VERIFIED (nuance) |

Also confirmed while reading Table 5 (these values are not GIVEN; the audit checks our side of each row):
- `NUM_STEPS 32`;
- `LR 0.00025`;
- `MAX_GRAD_NORM 10`;
- `LR_LINEAR_DECAY False`;
- `GAMMA 0.99`;
- `LAMBDA 0.65`.

The λ values in the paper's other tables differ: Craftax 0.5, SMAX 0.85, Overcooked 0.5. So 0.65 is the Atari value,
which supports the new first sentence of 7a ("tuned only on Atari").

## The one nuance, for Omar (UNVERIFIED detail, no number affected)

The authors' yaml comments `reward_clip: True` as "reward into -1, 1", and the report says "clipped to [−1, 1]". The
flag is executed by envpool, and the envpool documentation was not fetched. If envpool implements it as
sign(r) rather than clip(r, −1, 1), the authors' rewards are in {−1, 0, 1}, which is still inside [−1, 1].

Our argument holds either way: the +500 stage bonus becomes +1, the same as an ordinary good step. So no number
or claim changes. A stricter wording would be "clipped to [−1, 1] by envpool's reward_clip".

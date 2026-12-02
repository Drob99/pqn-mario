# Implementation audit against the PQN paper (step 11b)

Read-only audit of the rows marked "verify" in Omar's theory check. Every value comes from **our code** at
main 9709a48 (file:line), or from the run's `summary.json`. The authors' code (purejaxql `pqn_atari.py` /
`pqn_atari.yaml`) is used **only where our code or log already cited it**.

On Ibex the paper PDF cannot be read: no `pdftotext`, `pdftoppm` or PDF library is installed. Paper values
below are the ones already recorded in the repo (PROJECT_LOG, walkthroughs, code comments). Anything else
is marked **"verify on Mac"**.

The verdict column is "matches":
- **paper**: the PQN paper (as recorded);
- **code**: the authors' code (as cited), or the starter for DDQN;
- **neither**: a deliberate deviation, with the reason.

## 1. PQN optimizer

| item | our value | where | matches |
|---|---|---|---|
| optimizer | `torch.optim.Adam` (not RAdam) | `src/pqn.py:91` | **verify on Mac.** Paper Table 5 and the authors' optimizer line were never cited in the repo. |
| Adam eps | 1e-8 (PyTorch default; no `eps=` argument passed) | `src/pqn.py:91`; torch 2.14.1 `Adam(...).defaults['eps']` = 1e-08 | verify on Mac (not recorded) |
| learning rate | 2.5e-4 | `src/pqn.py:36`; not overridden by `pqn_mario` (`scripts/train_pqn.py:44, 59`) | paper (Table 5 lr 2.5e-4, recorded in `docs/walkthroughs/step03a-1.md:56`) |
| learning-rate decay | none: constant lr; no scheduler anywhere in `src/`, `scripts/`, `starter/` | `src/pqn.py:91`; `scripts/test_pqn.py:167` asserts lr unchanged after updates | verify on Mac (whether Table 5 / the authors anneal the lr was not recorded) |
| gradient clipping | global norm 10 | `src/pqn.py:37, 125-126` | paper (Table 5 MAX_GRAD_NORM 10, PROJECT_LOG step07b) |
| γ, λ | 0.99, 0.65 | `src/pqn.py:34-35` | paper (Table 5) |

## 2. LayerNorm modules

| item | our value | where | matches |
|---|---|---|---|
| elementwise affine | on: learned scale and bias (`nn.LayerNorm` default `elementwise_affine=True`, `bias=True`; printed in the step 11 smoke run) | `src/pqn_net.py:22, 62` | code (flax `LayerNorm` default use_scale/use_bias; authors' `pqn_atari.py` l.46-64, l.68, as cited at `src/pqn_net.py:17`) |
| eps | 1e-6 | `src/pqn_net.py:22` (convs), `:62` (dense) | code (flax default epsilon, cited at `src/pqn_net.py:22`) |
| conv layers: normalized shape | 64 channels, **per pixel** (`ChannelLayerNorm`: permute to channels-last, LayerNorm(64), permute back) | `src/pqn_net.py:13-25`; used after each conv, before the ReLU, at `:49-51` | code (authors normalize the last axis of channels-last tensors, flax `reduction_axes=-1`, `pqn_atari.py` l.46-64) |
| dense layer: normalized shape | 512 features, after `Linear(·, 512)`, before the ReLU | `src/pqn_net.py:62` | code (l.68) |
| output layer | no LayerNorm | `src/pqn_net.py:63` | code (l.88) |
| placement switch (step 11) | `'all'` (= `pqn`), `'none'` (= `pqn_noln`), `'dense'`, `'conv'` | `src/pqn_net.py:32-41` | `'dense'` is the paper's Eq. 5 placement (LN before the last layer); `'all'` is the authors' code |

## 3. DDQN baseline as run (`cand5m_ddqn`, config from `runs/cand5m_ddqn/0/summary.json`)

| item | value | where | matches |
|---|---|---|---|
| γ | 0.9 | `starter/train.py:17`; summary config | code (starter) |
| optimizer, lr | Adam, lr 2.5e-4 constant, eps 1e-8 (default) | `starter/ddqn.py:317`; `starter/train.py:18` | code (starter) |
| target network | hard copy of online → target every 2,000 updates (`sync_every`) | `starter/ddqn.py:354-355, 370-372`; `starter/train.py:23` | code (starter) |
| target | Double DQN: argmax from online, value from target, `r + (1 − done)·γ·Q_target(s', a*)` | `starter/ddqn.py:276-278` | code (starter) |
| loss | `nn.SmoothL1Loss()` (Huber, β = 1.0) | `starter/ddqn.py:318, 347` | code (starter) |
| gradient clipping | global norm 10 | `starter/ddqn.py:350`; `starter/train.py:27` | code (starter) |
| ε schedule | max(0.05, 1.0 · 0.99999^step), per env step; floor from step 299,572 | `starter/ddqn.py:321-323`; `starter/train.py:25-26`; eps_start 1.0 set by `scripts/ddqn_ref.py:59` | code (starter, from scratch per CLAUDE.md) |
| replay / batch | buffer 30,000, learning starts at 5,000, batch 32, one update per env step | `starter/train.py:19-22`; summary config | code (starter) |

## 4. λ-returns (`src/pqn.py:63-82`, called at `:253-254`)

| item | our behavior | where | matches |
|---|---|---|---|
| trace cutting | **Never cut.** Every step bootstraps with max_a Q(s_{t+1}, a), whatever action was taken; there is no "was a_t greedy?" test (Watkins' Q(λ) would have one). This is Peng's Q(λ). | `src/pqn.py:77-81` | paper Algorithm 1 / §4 recursion (as in the docstring `:67-70`). Whether the paper *names* it Peng's: verify on Mac. |
| rollout end | R_{T−1} = r + γ·max_a Q(s_T, a): `next_return` starts as `next_q_max[-1]` | `src/pqn.py:76` | paper (§4 / App. B.4) |
| terminal (incl. lost life) | R_t = r_t, no bootstrap: `(1 − terminal)` | `src/pqn.py:80` | paper |
| 2-1 guard (truncation) | bootstrapped from max_a Q of the **real** final observation, but not chained into R_{t+1} (λ = 0 at that step), because R_{t+1} belongs to the next episode | `src/pqn.py:72-73, 78`; real final obs from `src/vec_env.py:98-106` via `src/pqn.py:212` | neither (our addition: the authors treat every `done` as terminal, `pqn_atari.py` l.289, as cited in PROJECT_LOG step03a). 0 guard events in all official runs. |
| targets detached | `max_q` runs under `@torch.no_grad()`, so the targets carry no graph; the loss regresses Q(s, a) onto a constant | `src/pqn.py:101-104, 253-254, 120` | paper (Algorithm 1 l.14; authors' l.331, cited at `src/pqn.py:119`) |
| Q for the bootstraps | the current network, recomputed once per rollout before the epochs (no target network) | `src/pqn.py:253` | paper (no target network, §4) |

## 5. Lost life

| item | behavior | where | matches |
|---|---|---|---|
| PQN training | lost life = **terminal** for learning: `terminal = terminated \| life_lost`. The game itself goes on until game over, so the episode in `episodes.csv` spans all lives. | `src/pqn.py:141-145, 207-208`; `life_lost` from `src/vec_env.py:52` (the starter's rule) | code: starter (`starter/train.py:56-58`). Authors' handling of lives: verify on Mac (not cited). |
| DDQN training | stored with `done = terminated or life_lost` | `starter/train.py:56-58` | code (starter) |
| held-out episode | `make_env(start='2-1', one_stage=True)`: the episode ends at the flag or at the **first death** | `starter/mario_env.py:51`; protocol `docs/preregistration.md:96-99` | pre-registered §d |

## 6. Descriptive numbers: `ddqn` vs `pqn` (no verdict; no criterion exists for this comparison)

Computed with the 08a definitions (`scripts/analyse_cand5m.py:37-41`) from `results/data/*/episodes.csv.gz`
(main 12cdb61 and later); wall-clock from `summary.json`.
- **S** = mean `stages_cleared` over the training episodes that end in the last 500k env steps.
- **1-1 clear share** = mean of the five last 100k-window shares of episodes with `stages_cleared ≥ 1`.

| condition | seed | S (last 500k) | episodes in window | 1-1 clear share (last 500k) | wall-clock | env steps/s | node |
|---|---|---|---|---|---|---|---|
| ddqn | 0 | 0.7756 | 1,043 | 0.6863 | 10.63 h | 130.6 | gpu214-10 |
| ddqn | 1 | 0.8014 | 1,017 | 0.7239 | 11.16 h | 124.4 | gpu213-14 |
| ddqn | 2 | 0.8367 | 992 | 0.7475 | 11.07 h | 125.5 | gpu507-07 |
| pqn | 0 | 1.2404 | 811 | 0.9450 | 1.39 h | 996.2 | gpu210-14 |
| pqn | 1 | 1.2826 | 789 | 0.9250 | 1.35 h | 1,029.6 | gpu211-10 |
| pqn | 2 | 1.2706 | 787 | 0.9354 | 1.61 h | 864.4 | gpu211-10 |

Mean [min, max] over seeds:
- **ddqn:** S 0.8046 [0.7756, 0.8367]; share 0.7192 [0.6863, 0.7475].
- **pqn:** S 1.2646 [1.2404, 1.2826]; share 0.9352 [0.9250, 0.9450].

Caveats:
- These are training episodes, at ε = 0.05 for both (DDQN reaches the floor at step 299,572; PQN at
  300k).
- The budgets are equal (5M env steps), but DDQN uses 1 env and PQN 16.
- The wall-clock compares different node types: A100/V100 mix, see `summary.json`.

## Open rows, answered (step 11c)

Paper rows were read by Omar on his Mac (2026-12-02). Author-code rows were read from purejaxql on GitHub at
commit 47af6d7 (`mttga/purejaxql`, main on 2026-12-02), as raw files.

| item | paper / authors | ours | matches |
|---|---|---|---|
| optimizer | RAdam in all experiments (paper App. C), reported as giving no score improvement over Adam, only robustness to its epsilon. Authors' code: `optax.radam(learning_rate=lr)` (`purejaxql/pqn_atari.py` l.196). | Adam (`src/pqn.py:91`) | **neither: stated deviation** (Adam instead of RAdam) |
| Adam/RAdam epsilon | not given in Table 5 | 1e-8 (PyTorch default) | not comparable (paper gives no value) |
| lr decay | Table 5: `LR_LINEAR_DECAY = False`; authors' code `pqn_atari.yaml` l.14 `LR_LINEAR_DECAY: False`, used at `pqn_atari.py` l.181 | constant lr, no scheduler | paper and code |
| "Peng's Q(λ)" | The paper never uses that name for its target. It calls it a parallel variant of Daley & Amato (2019); Peng & Williams (1994) appears only in related work (App. A.4). | Our docs call it Peng-style (trace never cut, §4 above) | **the identification is ours.** The behavior (no cut) is read from the code; the name is not the paper's. |
| lost life (authors' Atari) | Paper: not stated. Authors' code: `pqn_atari.yaml` l.20-21 `ENV_KWARGS: episodic_life: True  # lost life -> done, increases sample efficiency, may hurt in some games`, passed to the envpool env at `pqn_atari.py` l.129. | lost life = terminal for learning (`src/pqn.py:141-145`) | code (both treat a lost life as terminal; theirs via envpool's episodic_life, ours via `life_lost`) |

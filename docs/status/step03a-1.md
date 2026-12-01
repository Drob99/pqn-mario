```
STATUS REPORT — step03a-1
Goal of this step:
  The PQN learner: the Q-network with a LayerNorm switch, lambda-returns, the epsilon schedule and one
  update (2 epochs x 4 minibatches of 128), with CPU tests. No rollout loop yet (03a-2).

What I built:
  src/pqn_net.py      build_pqn_net: starter QBranch + MarioQNet layer sizes; use_layernorm puts LayerNorm
                      after each conv (per pixel, over channels) and after the 512 layer, before ReLU,
                      as in purejaxql pqn_atari.py l.46/55/64/68 (commit 47af6d7); final_layer_l2 (Eq. 9)
  src/pqn.py          PQNConfig (Table 5 at 16 envs), epsilon, lambda_returns (B.4 + truncation),
                      PQNAgent.select_actions / max_q / update (0.5 x MSE, Alg. 1 l.14; grad clip 10)
  scripts/test_pqn.py hand-computed lambda-return example (terminal and truncation), lambda=0 = one-step
                      targets, shapes, LN-off == starter online branch, one update per LN setting
  PROJECT_LOG.md      step02b decisions + claims, LayerNorm prediction (before code), 03a decisions

How I verified it:
  Authors' code: curl of purejaxql pqn_atari.py + config/alg/pqn_atari.yaml (commit 47af6d7);
    flax LayerNorm reduction_axes = -1 (flax/linen/normalization.py).
  source scripts/env.sh && python scripts/test_pqn.py   (cn509-07-l, CPU) -> PQN_TESTS_OK
    update, LN on:  td_loss 0.5652, grad_norm 5.0385, |Q| mean 0.3642, max 1.887
    update, LN off: td_loss 0.4849, grad_norm 0.114,  |Q| mean 0.0342, max 0.0882
  Mutation check of the hand example: first version (lambda 0.5) did NOT catch swapped lambda/(1-lambda);
    with lambda 0.8: swapped lambda caught, ignored truncation caught, ignored terminal caught.
  git diff --stat 0caf77d -- starter/  -> empty

Results / measurements:
  Tests only; no training runs in this part.

Expected vs. observed:
  LayerNorm prediction (|Q| larger and max_x worse without LN, no certain divergence) is logged;
  it is tested by the smoke runs (03a-3), not here.

Surprises / risks:
  - Authors' LayerNorm is per pixel over channels (flax last axis), not over the whole feature map.
  - Authors treat every envpool done as terminal; we bootstrap the 2-1 truncation from the real final
    obs via one batched forward of max Q over the real next observations (512 per rollout).
  - Weight init kept at PyTorch default (starter), not the authors' He-normal: the LN switch stays the
    only difference from the baseline network.
  - 255 lines including the 84-line test file, above the ~190 I estimated.

Questions for Omar:
  1. Keep PyTorch default init (starter) or switch to He-normal as in the authors' code?

Suggested next step: 03a-2, the 16-env rollout loop, logging, checkpoints, 2-1 guard, 2,000-step test.

Walkthrough:             docs/walkthroughs/step03a-1.md
Commit:                  the commit that adds this file. A file cannot contain its own commit's
                         hash, so look it up: git log -1 --format=%h -- docs/status/step03a-1.md
```

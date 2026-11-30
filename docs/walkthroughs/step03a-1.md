# Step 03a-1 walkthrough: the PQN learner (network, λ-returns, one update)

## Big picture

PQN (Gallici et al., ICLR 2025) is Q-learning with three changes from the starter DDQN:
1. **No replay buffer.** 16 envs play for T = 32 steps. The 512 transitions are used for a few
   gradient steps (2 epochs × 4 minibatches of 128), then thrown away (Algorithm 1).
2. **No target network.** The targets use the current network. §3 argues this is stable when the
   network has **LayerNorm** (Theorem 2), with optional ℓ2 on the final layer (Eq. 9).
3. **λ-returns.** Each target mixes the one-step bootstrap with the rest of the rollout (§4,
   Appendix B.4). λ = 0.65 was clearly best in Atari (Fig. 6c).

This step builds only the learner: the network, the target computation and the update. The
rollout loop over the vectorised env (03a-2) feeds it.

```
rollout (03a-2): obs, prev_action, action, reward, terminal, truncated, real next obs   (T x 16)
      │
      ├─ max_q(real next obs, action)       → next_q_max   (T x 16)   one batched forward
      ├─ lambda_returns(...)                → targets R_t  (T x 16)
      └─ update(flattened 512 samples)      → 8 gradient steps, logs
```

## `src/pqn_net.py`

- **Why a new file and not the starter `MarioQNet`:** we need LayerNorm inside the CNN and the head,
  and PQN has no target network. `MarioQNet` always builds two branches. We reuse the starter's
  `QBranch` (imported from `starter/ddqn.py`), which concatenates the one-hot previous action to the
  CNN features, exactly as the baseline does.
- **`ChannelLayerNorm`**: where the authors' code puts LayerNorm (purejaxql `pqn_atari.py`, commit
  47af6d7):
  - after each of the 3 convs and after the 512-unit dense layer, always *before* the ReLU (l.46,
    55, 64, 68);
  - not on the output layer (l.88).

  Flax's `LayerNorm` normalises over the **last axis only** (`reduction_axes = -1`), and their
  tensors are channels-last (l.84). So on a conv output it normalises the 64 channels **at each
  pixel separately**. PyTorch is channels-first, so we permute to channels-last, apply
  `nn.LayerNorm(64)` and permute back. `nn.LayerNorm([C, H, W])` would normalise over the whole
  feature map, which is different. `eps = 1e-6` matches flax.
- **`build_cnn` / `build_head`**: the starter's layers in the starter's order. `_norm` inserts a
  LayerNorm only when the switch is on. With the switch off, the `nn.Sequential` indices, and so the
  parameter names (`cnn.0`, `cnn.2`, `cnn.4`, `head.0`, `head.2`), are identical to the starter's.
  The test loads a `MarioQNet.online` state dict into it and gets identical outputs.
  - **Deviation from the authors' code: initialisation.** We keep PyTorch's default init (as in
    the starter); the authors use He-normal (`pqn_atari.py` l.44, 53, 62, 67). Algorithm 1 and §4
    don't specify an init. Keeping the starter's makes LayerNorm the only network difference from
    the baseline, which the "LN off == starter online branch" test checks (Omar's decision).
- **`final_layer_l2`**: ½‖w‖² of the output layer's weights. PQN Eq. (9) adds an ℓ2 term on the
  final layer; §3.2 says to use it "sparingly … initially only over the final layer weights". It is
  off by default (`l2_final = 0`): the paper found LayerNorm alone enough everywhere except Baird's
  counterexample.

## `src/pqn.py`

- **`PQNConfig`**: Table 5 values. NUM_STEPS 32, 2 epochs, γ 0.99, λ 0.65, lr 2.5e-4, max grad
  norm 10, ε from 1.0 to 0.001 over the first 10% (`EPS_DECAY 0.1` in the authors' yaml).
  `num_minibatches = 4` keeps Table 5's minibatch of 128, and so its 1 gradient step per 64 env
  steps, at 16 envs. `reward_scale` defaults to 1.0; the smoke runs set 1/15 (Omar's decision).
- **`epsilon()`**: linear decay as a function of env steps summed over the envs.
- **`lambda_returns()`**: the recursion from Appendix B.4, written backwards in time.
  - **What it computes.** Start from the definition: the λ-return is a weighted average of n-step
    returns. Pulling out the first reward turns it into "this reward, plus γ times a mix of (a)
    the λ-return from the next step and (b) the one-step bootstrap max Q(s_{t+1})".
    - λ = 0 is plain one-step Q-learning (tested).
    - Larger λ trusts the actual rollout more and the current Q less.
  - **Terminal** (death, lost life, stall kill, game over): R_t = r_t. There is no future.
  - **Rollout end:** R_{T−1} = r + γ max Q(s_T). The code gets this by seeding `next_return` with
    `next_q_max[-1]`, which makes the general formula collapse to that. The authors do the same
    (l.293).
  - **Truncation (our addition, for the 2-1 guard):** the episode is cut, not finished, so we still
    bootstrap from max Q of the real final state. But R_{t+1} belongs to the *next* episode, so we
    use λ = 0 at that step.
  - `next_q_max[t]` must be max Q of the **real** s_{t+1}. With auto-reset, the observation returned
    after a done is already the next episode's first frame. `src/vec_env.real_next_obs` gives the
    real one; 03a-2 uses it.
- **`PQNAgent`**: the only class, because it holds state (network + Adam).
  - `select_actions`: ε-greedy, with an independent coin per env, as the authors' `vmap` does.
  - `max_q`: the bootstrap values. The network also takes the previous action, so for s_{t+1} that
    is a_t.
  - `update`: 2 epochs; each epoch shuffles the 512 samples into 4 minibatches.
    - Loss: ½ × mean squared error between Q(s, a) and R^λ (Algorithm 1 l.14; authors' l.331),
      plus the optional ℓ2.
    - Gradient clipping at norm 10. `clip_grad_norm_` returns the norm *before* clipping, which is
      the one worth logging.
    - It logs the mean TD loss, the mean gradient norm, mean |Q| and max |Q|. These are the numbers
      the LayerNorm prediction is about.

## `scripts/test_pqn.py`

- **Hand example** (γ 0.9, λ 0.8): the expected numbers are worked out in the docstring. λ is 0.8
  on purpose: with 0.5, swapping λ and 1 − λ gives the same answer. A mutation check showed the
  first version (λ = 0.5) missed that bug. With 0.8 the test catches all three mutations tried:
  swapped λ, ignored truncation, ignored terminal.
- **λ = 0**: random rewards and Q-values; the targets must equal the one-step targets.
- **Networks**:
  - output shape (5, 8) with the switch on and off;
  - 7 LayerNorms when on (3 conv + 1 dense, plus 3 inner `nn.LayerNorm`s inside the
    `ChannelLayerNorm` wrappers);
  - off = the starter's branch, with the state dict loaded strictly and identical outputs;
  - `ChannelLayerNorm` gives mean 0 and variance 1 over the channels at every pixel.
- **ε and update**: the schedule values; then for both switch settings, one update on a random
  512-sample rollout gives finite logs and changes every parameter.

The 2,000-step run on 4 envs needs the rollout loop, so it is in 03a-2.

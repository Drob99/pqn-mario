# Selim 01: LayerNorm placement plan

## Big picture

This step prepares Variation 2. The project already compares PQN with and without LayerNorm:
`pqn` has LN everywhere and `pqn_noln` has LN nowhere. The theory in PQN Section 3.2 predicts that
the final-layer part of the network is the important one, so this variation tests dense-only LN and
the optional conv-only LN against those two existing arms.

No source code, configuration, test, fixture, or report file is changed in this step.

## CPU environment

The repository has a fresh `.venv` created with CPython 3.13. CPU-only packages needed for a network
import and forward pass are installed there: Torch 2.8.0, NumPy 2.3.5, Gymnasium, Gym Super Mario
Bros, the course `nes-py` source wheel, and Pillow.

The smallest source import check used:

```bash
source scripts/env.sh
python - <<'PY'
import torch
from nes_py.fastmario import COURSE_MOVEMENT
from src.pqn_net import build_pqn_net
...
PY
```

`nes-py` could be built and imported from the course source wheel on this laptop, so no NES import
problem remains for the CPU network check. It is not needed for the numerical network itself, but
the existing import path goes through `starter/ddqn.py` and `starter/mario_env.py`, which import
`nes_py`; the dependencies above are therefore needed unless that starter import chain is later
isolated.

The CPU check passed:

```text
torch 2.8.0
action_dim 8
ln True output (2, 8)
ln False output (2, 8)
```

This is verification of `pqn_net.py` only: no environment was stepped and no training was run.

## `src/pqn_net.py`: block by block

### Imports and `ChannelLayerNorm`

`torch` and `nn` provide the tensors and modules. `build_pqn_net` imports `QBranch` from
`starter/ddqn.py`; this wrapper owns the CNN, receives the current observation and previous action,
and joins them before the dense head.

`ChannelLayerNorm` replaces a channels-last `nn.LayerNorm` over channels at each spatial pixel. It
permutes `(B,C,H,W)` to `(B,H,W,C)`, applies `nn.LayerNorm(channels, eps=1e-6)`, and permutes back.
It therefore computes one mean and variance from the 64 channels for each batch item and each
`(H,W)` position. It does **not** share statistics across batch items or spatial pixels.

The contrast with BatchNorm is that BatchNorm uses each channel's statistics across the batch and
spatial positions and changes behavior in training/evaluation modes. LayerNorm here uses a different
statistic for each item/pixel and is independent of the batch.

### `_norm` and `build_cnn`

`_norm(layer, use_layernorm)` inserts the supplied LN module when the flag is true.

For input `(B,4,64,84)`, the current CNN has:

| Module | Input shape | Output shape |
|---|---|---|
| Conv2d 4 -> 64, kernel 8, stride 4 | `(B,4,64,84)` | `(B,64,15,20)` |
| optional ChannelLayerNorm(64) | `(B,64,15,20)` | `(B,64,15,20)` |
| ReLU | `(B,64,15,20)` | `(B,64,15,20)` |
| Conv2d 64 -> 64, kernel 4, stride 2 | `(B,64,15,20)` | `(B,64,6,9)` |
| optional ChannelLayerNorm(64) | `(B,64,6,9)` | `(B,64,6,9)` |
| ReLU | `(B,64,6,9)` | `(B,64,6,9)` |
| Conv2d 64 -> 64, kernel 2, stride 1 | `(B,64,6,9)` | `(B,64,5,8)` |
| optional ChannelLayerNorm(64) | `(B,64,5,8)` | `(B,64,5,8)` |
| ReLU | `(B,64,5,8)` | `(B,64,5,8)` |
| Flatten | `(B,64,5,8)` | `(B,2560)` |

In module order, the LN modules are the fourth, seventh, and tenth child modules in `cnn` when LN is
on: `cnn.1`, `cnn.4`, and `cnn.7`.

### `build_head`

The dense head receives the 2560 flattened CNN features plus the 8-dimensional one-hot previous
action, giving 2568 inputs:

| Module | Input shape | Output shape |
|---|---|---|
| Linear(2568,512) | `(B,2568)` | `(B,512)` |
| optional nn.LayerNorm(512) | `(B,512)` | `(B,512)` |
| ReLU | `(B,512)` | `(B,512)` |
| Linear(512,8) | `(B,512)` | `(B,8)` |

The dense LN is `head.1` and normalises over the final axis: one 512-component mean and variance per
batch item. The output linear is `head.3`; it has no LN.

### Previous-action input and Eq. (5)

`QBranch.forward` first normalizes uint8 observations by 255, runs `cnn`, one-hot encodes
`prev_action`, and concatenates it with the CNN features:

```text
cnn_features concat one_hot(previous_action)
        |
        v
head: Linear(2568,512) -> LN(512) -> ReLU -> Linear(512,8)
```

The previous-action input enters **before** the dense LN, as part of the 2568-input vector. It is
not added after LN. It therefore remains inside the input to the dense affine transformation rather
than being a separate term added to the normalized hidden representation.

PQN Eq. (5) is:

```text
Q(x) = w^T sigma(LayerNorm(Mx))
```

Here the theory's `M` is represented by `head.0.weight`/`head.0.bias`, applied after concatenating
image features and previous-action features; the LN is `head.1`; `sigma` is `head.2` (`ReLU`); and
`w` is `head.3.weight`, with the output bias `head.3.bias` as the corresponding readout bias.
This is structurally close to Eq. (5). The only mismatch is that the real network also uses a
convolutional feature map before `M`, and the previous-action one-hot vector is concatenated into
`Mx` rather than being absent from the theoretical input.

For the all-LN network, the final output linear is also the module used by `final_layer_l2`
(`net.head[-1]`), but Eq. (9) is not used because `l2_final` defaults to 0.

## Existing LN configuration

`PQNConfig` in `src/pqn.py` currently has `use_layernorm: bool = True`. The network is built in
`PQNAgent.__init__` with:

```python
self.net = build_pqn_net(state_dim, action_dim, cfg.use_layernorm).to(cfg.device)
```

`build_pqn_net` forwards that flag to both `build_cnn` and `build_head`.

`CONFIGS['pqn_mario']` in `scripts/train_pqn.py` sets `MARIO` plus `use_layernorm=True`.
`pqn_noln` is represented by `use_layernorm=False` in the `ln_off` grid entries. Run names come
from `CAND5M_GRID`: `ln_on` / `ln_off`; Slurm writes them below
`runs/cand5m_pqn/<ln_on|ln_off>/<seed>/`.

## State_dict baseline

The CPU check recorded these ordered keys and shapes.

All LN:

```text
cnn.0.weight: (64, 4, 8, 8)
cnn.0.bias: (64,)
cnn.1.norm.weight: (64,)
cnn.1.norm.bias: (64,)
cnn.3.weight: (64, 64, 4, 4)
cnn.3.bias: (64,)
cnn.4.norm.weight: (64,)
cnn.4.norm.bias: (64,)
cnn.6.weight: (64, 64, 2, 2)
cnn.6.bias: (64,)
cnn.7.norm.weight: (64,)
cnn.7.norm.bias: (64,)
head.0.weight: (512, 2568)
head.0.bias: (512,)
head.1.weight: (512,)
head.1.bias: (512,)
head.3.weight: (8, 512)
head.3.bias: (8,)
```

No LN:

```text
cnn.0.weight: (64, 4, 8, 8)
cnn.0.bias: (64,)
cnn.2.weight: (64, 64, 4, 4)
cnn.2.bias: (64,)
cnn.4.weight: (64, 64, 2, 2)
cnn.4.bias: (64,)
head.0.weight: (512, 2568)
head.0.bias: (512,)
head.2.weight: (8, 512)
head.2.bias: (8,)
```

No LN is intentionally the starter-like module layout and parameter-name pattern. A real checkpoint
round-trip is additionally checked in selim-02.

## `selim-02` implementation plan

1. Before touching `src/pqn_net.py`, create:
   - `tests/fixtures/pqn_net_keys_all.json`
   - `tests/fixtures/pqn_net_keys_none.json`

   Each JSON file will contain the ordered `{name: shape}` state_dict list, recorded from
   `build_pqn_net(..., use_layernorm=True/False)` on `main`. Commit these alone as
   `selim-02a: fixtures from main`.

2. Add `placement: str | None = None` to `PQNConfig`, while retaining `use_layernorm: bool = True`.
   In `PQNAgent`, pass both values to `build_pqn_net`.

3. In `src/pqn_net.py`, add the smallest placement switch:

   ```text
   placement ∈ {"all", "none", "dense", "conv"}
   all  -> conv LN + dense LN
   none -> no LN
   dense -> dense LN only
   conv -> three conv LN only
   ```

   Resolve `placement=None` from `use_layernorm`:
   `True -> all`, `False -> none`. This keeps every existing checkpoint, config, and caller working.
   Explicit placements are validated and override the legacy flag.

   The module-layout rule must preserve all/none exactly: `all` inserts the existing ChannelLayerNorm
   modules and dense head LN in the existing positions; `none` inserts no LN. Dense adds only
   `head.1` and conv adds only `cnn.1`, `cnn.4`, and `cnn.7`.

4. Add `CONFIGS['pqn_ln_dense']` and `CONFIGS['pqn_ln_conv']` in `scripts/train_pqn.py` as copies of
   `pqn_mario` with only `placement="dense"` or `placement="conv"`. Add a later grid or run entries
   only if the existing training dispatch pattern requires it; for this variation the condition-run
   names remain `ln_dense` and `ln_conv` as specified by `docs/conditions.md`.

5. Add `tests/test_ln_placement.py`:
   - assert the number and names of conv/dense LN modules for all four placements;
   - assert a random uint8 `(B,4,64,84)` batch produces `(B,8)`;
   - load the all/none fixtures and compare ordered keys and shapes exactly;
   - compare each new config against `PQNConfig(**CONFIGS['pqn_mario'])` and assert exactly one field
     differs and it is `placement`;
   - save an all-placement state_dict and load it into a fresh all-placement network with
     `strict=True`.

## EQ (5) and test significance

The `dense` arm is the arm closest to PQN Eq. (5): the first 512-unit affine layer produces the
hidden vector, LN normalizes that vector, ReLU applies `sigma`, and the final linear applies `w`.
It differs from the equation only by the real CNN feature map and concatenated previous-action input.

The `conv` arm tests whether conv LN alone has a meaningful effect. The 2x2 result is dense-only,
conv-only, both (pqn), or neither (pqn_noln).

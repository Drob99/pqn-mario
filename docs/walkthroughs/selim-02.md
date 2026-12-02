# Selim 02: LayerNorm placement switch

## Big picture

This step implements Variation 2 while keeping `pqn` and `pqn_noln` unchanged. The network has
one placement switch, so every arm uses the same CNN, dense head, previous-action concatenation,
initialisation, and output layout.

The fixture commit came first:

```text
bc1689e4556fc20f7f02b4075f7758c2cfce6130 selim-02a: fixtures from main
```

It contains only the original ordered `state_dict` keys and shapes for all-LN and no-LN networks.

## Placement resolution

`src/pqn_net.py` defines `VALID_PLACEMENTS = {'all', 'none', 'dense', 'conv'}` and
`resolve_placement(use_layernorm, placement)`.

- `placement=None`, `use_layernorm=True` resolves to `all`.
- `placement=None`, `use_layernorm=False` resolves to `none`.
- An explicit placement overrides `use_layernorm`.
- Invalid placement text raises `ValueError`.

This keeps old callers and old checkpoints working while allowing the new four-way switch.

`build_cnn` adds LN after each conv only for `all` or `conv`. `build_head` adds LN after the
512-unit dense layer only for `all` or `dense`. The existing all and none module layouts are
unchanged exactly.

## Previous-action input and Eq. (5)

`QBranch.forward` in `starter/ddqn.py` runs the uint8 frames through the CNN, one-hot encodes the
previous action, concatenates the 2560 CNN features and 8 action features, and passes the
2568-vector to `head`.

The dense placement is the arm closest to PQN Eq. (5):

```text
Q(x) = w^T sigma(LayerNorm(Mx))
```

- `head.0`: `M`, the linear transform from 2568 features to 512 hidden units.
- `head.1`: LayerNorm for the `dense` and `all` placements.
- `head.2`: `sigma`, ReLU.
- `head.3`: `w`, the final action-output weights.

The previous-action one-hot vector enters before this dense LN. It is therefore part of `Mx`, not
an input added after normalization. The real network also uses convolutional feature extraction,
so it matches the theory's final-layer structure but is not an exact mathematical copy of Eq. (5).

## `src/pqn.py`

Only two approved locations are changed:

- `PQNConfig` line 43 adds `placement: str | None = None`.
- `PQNAgent.__init__` line 90 passes `cfg.placement` to `build_pqn_net`.

The dataclass default makes old `agent_cfg` dictionaries load without a placement field.

## Configs and grids

`scripts/train_pqn.py` adds:

```text
pqn_ln_dense: pqn_mario with placement="dense"
pqn_ln_conv:  pqn_mario with placement="conv"
```

Both retain `use_layernorm=True`, so exactly one field changes. They are also used by the existing
named configuration test and may be run under the experiment grid.

## Tests

`tests/test_ln_placement.py` checks:

- LN counts and positions for all/none/dense/conv.
- Forward shape `(B,4,64,84) uint8 -> (B,8)`.
- Legacy all/none keys and shapes against both JSON fixtures.
- Strict state_dict loading for all.
- Explicit placement overriding `use_layernorm=False`.
- Invalid placement rejection.
- Dense and conv configs differing from `pqn_mario` only in `placement`.
- Old saved config dictionaries without placement loading with `placement=None`.

`scripts/test_pqn.py` keeps its existing suite and adds the two placement configs to the exact-one-
field variation assertion.

## Verification

Commands and results:

```text
source scripts/env.sh
python tests/test_ln_placement.py
LN_PLACEMENT_TESTS_OK

python scripts/test_pqn.py
PQN_TESTS_OK
```

The full suite was rerun on the Linux virtual workstation `KW61144` with Python 3.13.18,
PyTorch 2.14.1+cu126 and a Tesla V100. It completed with `PQN_TESTS_OK` and exit status 0.
The deliberate `lr=1e6` test produced non-finite values and stopped at 128 environment steps as
expected, confirming the existing non-finite guard rather than an experiment failure.

On macOS, the same script reached the final machine-information step before stopping because
`/proc/cpuinfo` does not exist there. That was a platform limitation in the existing runner; the
successful Linux run verifies the complete suite in the target environment.

The pure legacy test subset was run directly and passed:

```text
PQN_PURE_TESTS_OK
```

It included 9 variation configs and printed:

```text
9 variation configs: one field each vs pqn_mario; grids in §i order
```

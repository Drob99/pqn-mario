# Selim 02b: Activation Norm Diagnostic

## Big Picture

The placement experiment measures whether LayerNorm belongs after the convolutions, after the 512-unit hidden layer, at both sites, or nowhere. This diagnostic asks what scale of activation reaches each possible LayerNorm site in the trained networks. It is descriptive only: it helps explain the placement verdict but never changes that verdict.

The script performs one CPU forward pass on a fixed batch from training level 1-1. It does not create a Mario environment, train a network, change a checkpoint, or inspect held-out level 2-1.

## Inputs and Checkpoint Identity

`scripts/activation_norms.py` accepts:

- `--checkpoints`: final PQN checkpoint paths for the four conditions and three seeds.
- `--obs`: an NPZ file containing `obs`, a uint8 array shaped `(N,4,64,84)`, and `prev_actions`, an integer array shaped `(N,)`.
- `--out`: the output CSV path, normally `results/analysis/activation_norms.csv`.

The existing `src.pqn.load_checkpoint` loader rebuilds every network on CPU and loads its state dict strictly. The checkpoint's `agent_cfg.experiment` maps to the condition ids in `docs/conditions.md`; unknown experiment names are rejected instead of guessed. The checkpoint config supplies the seed and resolves the effective placement through the same `resolve_placement` function used by training.

## Why Hooks Attach to Conv and Dense Outputs

A network with no LN has no normalization module to hook. The four affine layers always exist, however. The output of each conv or the first dense layer is exactly the tensor that enters LN when LN is present. Forward hooks therefore attach to:

1. `conv1` output;
2. `conv2` output;
3. `conv3` output;
4. the 512-unit `dense` output.

This records all possible normalization sites for `all`, `none`, `dense`, and `conv` without changing `src/pqn_net.py`. Hooks are removed in a `finally` block, including if the forward pass fails.

## Norm Axes

`ChannelLayerNorm` normalizes the 64 channels independently at each pixel. For a conv tensor `(B,C,H,W)`, the diagnostic moves channels last, computes the L2 norm over `C`, then averages over the batch and spatial positions. For the dense tensor `(B,512)`, it computes the L2 norm over the 512 features and averages over the batch. These are the pre-normalization axes each LN would see, rather than one flattened norm whose size would depend strongly on spatial resolution.

The same hooked forward pass returns Q-values. The CSV repeats the batch's `max_abs_q` on each of that checkpoint's four layer rows, giving one row per `(condition, seed, layer)` as required.

## Output

The CSV columns are:

```text
condition,seed,placement,layer,mean_l2_norm,max_abs_q
```

Four conditions times three seeds times four layers produce 48 rows. Omar creates the fixed 1-1 batch and runs the script on the official final checkpoints; this step does not fabricate the final CSV locally.

## Tests

`tests/test_activation_norms.py` uses randomly initialized CPU networks for all four placements. It checks:

- known all-ones tensors give `sqrt(C)` for conv channels and `sqrt(D)` for dense features;
- hooked Q-values are bit-identical to a plain forward pass;
- removing the hooks leaves a later forward pass bit-identical too;
- all four layer names are recorded for every placement;
- four synthetic checkpoints plus one NPZ batch produce 16 finite CSV rows with the correct condition ids and placements.

Verification:

```text
python tests/test_activation_norms.py
ACTIVATION_NORMS_TESTS_OK

python tests/test_ln_placement.py
LN_PLACEMENT_TESTS_OK

targeted scripts/test_pqn.py network and config tests
TARGETED_EXISTING_TESTS_OK
```

No trained checkpoint, Mario environment, or held-out observation was used.

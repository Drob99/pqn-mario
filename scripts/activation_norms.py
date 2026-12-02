"""Measure pre-LayerNorm activations from PQN checkpoints on one fixed observation batch.

The diagnostic is descriptive: it never runs Mario or changes a network. Conv norms use the
channel axis at each pixel; the dense norm uses its 512-feature axis.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.pqn import load_checkpoint
from src.pqn_net import resolve_placement


CONDITIONS = {
    'cand5m_pqn/ln_on': 'pqn',
    'cand5m_pqn/ln_off': 'pqn_noln',
    'var_lnplace/ln_dense': 'pqn_ln_dense',
    'var_lnplace/ln_conv': 'pqn_ln_conv',
}
FIELDS = ('condition', 'seed', 'placement', 'layer', 'mean_l2_norm', 'max_abs_q')


def _mean_l2(x: torch.Tensor) -> float:
    """Mean norm over the batch (and pixels for conv output), along the possible LN axis."""
    if x.ndim == 4:  # ChannelLayerNorm sees (B, H, W, C) and normalizes C.
        x = x.permute(0, 2, 3, 1)
    return x.float().norm(dim=-1).mean().item()


def measure_network(net: nn.Module, obs: torch.Tensor,
                    prev_actions: torch.Tensor) -> tuple[dict[str, float], torch.Tensor]:
    """Run one unchanged forward pass and return pre-LN norms plus its Q-values."""
    convs = [module for module in net.cnn if isinstance(module, nn.Conv2d)]
    dense = next(module for module in net.head if isinstance(module, nn.Linear))
    layers = [(f'conv{i}', module) for i, module in enumerate(convs, 1)] + [('dense', dense)]
    if len(convs) != 3:
        raise ValueError(f'expected three conv layers, found {len(convs)}')
    norms, handles = {}, []

    def capture(name):
        return lambda _module, _inputs, output: norms.__setitem__(name, _mean_l2(output))

    try:
        handles = [module.register_forward_hook(capture(name)) for name, module in layers]
        with torch.no_grad():
            q = net(obs, prev_actions)
    finally:
        for handle in handles:
            handle.remove()
    return norms, q


def checkpoint_rows(path: Path, obs: torch.Tensor, prev_actions: torch.Tensor) -> list[dict]:
    """Load one checkpoint on CPU and produce its four CSV rows."""
    agent = load_checkpoint(path, device='cpu')
    agent.net.eval()
    experiment = agent.cfg.experiment
    if experiment not in CONDITIONS:
        raise ValueError(f'{path}: unknown condition experiment {experiment!r}')
    placement = resolve_placement(agent.cfg.use_layernorm, agent.cfg.placement)
    norms, q = measure_network(agent.net, obs, prev_actions)
    max_abs_q = q.abs().max().item()
    return [{'condition': CONDITIONS[experiment], 'seed': agent.cfg.seed, 'placement': placement,
             'layer': layer, 'mean_l2_norm': value, 'max_abs_q': max_abs_q}
            for layer, value in norms.items()]


def load_batch(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Read `obs` uint8 (N,4,64,84) and `prev_actions` integer (N,) from an npz file."""
    with np.load(path) as batch:
        obs, prev = batch['obs'], batch['prev_actions']
    if obs.dtype != np.uint8 or obs.ndim != 4 or obs.shape[1:] != (4, 64, 84):
        raise ValueError(f'obs must be uint8 (N,4,64,84), got {obs.dtype} {obs.shape}')
    if prev.shape != (len(obs),) or not np.issubdtype(prev.dtype, np.integer):
        raise ValueError(f'prev_actions must be integer (N,), got {prev.dtype} {prev.shape}')
    return torch.from_numpy(obs), torch.as_tensor(prev, dtype=torch.long)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', type=Path, nargs='+', required=True)
    parser.add_argument('--obs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    obs, prev = load_batch(args.obs)
    rows = [row for path in args.checkpoints for row in checkpoint_rows(path, obs, prev)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(f'wrote {len(rows)} rows to {args.out}')


if __name__ == '__main__':
    main()

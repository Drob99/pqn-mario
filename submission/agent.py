"""Our submission interface, the same as starter/agent.py's: load_policy(path) -> .actions / .reset() / .act(obs).

Why not the starter's agent.py: it rebuilds a DDQNAgent, which has no LayerNorm, so it cannot load
a PQN checkpoint. This file rebuilds the Q-network with pqn_net.build_pqn_net instead, and takes every
architecture field from the checkpoint itself (step 12a: an LN-placement checkpoint must not be built
with the default placement).
- PQN checkpoints (src/pqn.py save_checkpoint) store the training config in 'agent_cfg', with
  'use_layernorm' and, since step 11, 'placement'.
- Starter DDQN checkpoints (save_policy) store the DDQN config, which has no 'use_layernorm'. With
  LayerNorm off, the PQN network is exactly the starter's online branch (same layers, same parameter
  names), so they load the same way.
So this one file can stand in for the starter's agent.py for both kinds of checkpoint.

verify.py imports `agent` from its own folder, so put this file and pqn_net.py next to verify.py
(see share/smoke_models/README.md).
"""
import numpy as np
import torch

from mario_env import validate_actions  # starter
from pqn_net import build_pqn_net       # our network file (src/pqn_net.py), copied next to this one


class GreedyQPolicy:
    """Greedy in Q. The network also sees the previous action (one-hot), as in training; it starts at 0 (NOOP)."""

    def __init__(self, net: torch.nn.Module, actions: list):
        self.net, self.actions, self.prev_action = net, actions, 0

    def reset(self) -> None:
        self.prev_action = 0

    @torch.no_grad()
    def act(self, obs) -> int:
        """obs: uint8 (4, 64, 84) frame stack -> action index."""
        q = self.net(torch.as_tensor(np.asarray(obs)).unsqueeze(0), torch.tensor([self.prev_action]))
        self.prev_action = int(q.argmax(dim=1).item())
        return self.prev_action


def saved_architecture(saved: dict) -> tuple[bool, str]:
    """(use_layernorm, placement) as recorded in the checkpoint; nothing is filled from a default."""
    cfg = saved['agent_cfg']
    if 'use_layernorm' not in cfg:  # starter DDQN checkpoint: the starter's network, no LayerNorm anywhere
        return False, 'none'
    if 'placement' in cfg and cfg['placement'] is not None:
        return cfg['use_layernorm'], cfg['placement']
    # Written before the placement field existed (or with it unset): then use_layernorm alone chose the net,
    # LN after every conv and the dense layer, or none (src/pqn_net.resolve_placement).
    return cfg['use_layernorm'], 'all' if cfg['use_layernorm'] else 'none'


def load_policy(path, device: str = 'cpu') -> GreedyQPolicy:
    saved = torch.load(path, map_location=device, weights_only=True)
    use_layernorm, placement = saved_architecture(saved)
    net = build_pqn_net(tuple(saved['state_dim']), int(saved['action_dim']), use_layernorm, placement)
    net.load_state_dict(saved['online_state_dict'], strict=True)  # every parameter must match the built net
    net.eval()
    return GreedyQPolicy(net, validate_actions(saved['actions']))

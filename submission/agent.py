"""Submission interface with the starter's form: load_policy(path) -> object with .actions, .reset(), .act(obs).

The starter's agent.py builds a DDQN network without LayerNorm, so it cannot load PQN checkpoints. This file builds
the network from the architecture saved in each checkpoint, which also loads starter DDQN checkpoints. Put it and
pqn_net.py next to the starter's verify.py.
"""
import numpy as np
import torch

from mario_env import validate_actions  # starter
from pqn_net import build_pqn_net       # a copy of src/pqn_net.py


class GreedyQPolicy:
    """Greedy policy; the network also takes the previous action, as in training, starting at 0 (NOOP)."""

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
    """(use_layernorm, placement) as saved in the checkpoint."""
    cfg = saved['agent_cfg']
    if 'use_layernorm' not in cfg:  # starter DDQN checkpoint: the starter's network, no LayerNorm anywhere
        return False, 'none'
    if 'placement' in cfg and cfg['placement'] is not None:
        return cfg['use_layernorm'], cfg['placement']
    # Checkpoints without a placement field: use_layernorm alone chose LN on every hidden layer or none.
    return cfg['use_layernorm'], 'all' if cfg['use_layernorm'] else 'none'


def load_policy(path, device: str = 'cpu') -> GreedyQPolicy:
    saved = torch.load(path, map_location=device, weights_only=True)
    use_layernorm, placement = saved_architecture(saved)
    net = build_pqn_net(tuple(saved['state_dim']), int(saved['action_dim']), use_layernorm, placement)
    net.load_state_dict(saved['online_state_dict'], strict=True)  # every parameter must match the built net
    net.eval()
    return GreedyQPolicy(net, validate_actions(saved['actions']))

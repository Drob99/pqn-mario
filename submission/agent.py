"""Our submission interface, the same as starter/agent.py's: load_policy(path) -> .actions / .reset() / .act(obs).

Why not the starter's agent.py: it rebuilds a DDQNAgent, which has no LayerNorm, so it cannot load
a PQN checkpoint. This file rebuilds the Q-network with pqn_net.build_pqn_net instead.
- PQN checkpoints (src/pqn.py save_checkpoint) record 'use_layernorm'.
- Starter DDQN checkpoints (save_policy) don't. With LayerNorm off, the PQN network is exactly the
  starter's online branch (same layers, same parameter names), so they load the same way.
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


def load_policy(path, device: str = 'cpu') -> GreedyQPolicy:
    saved = torch.load(path, map_location=device, weights_only=True)
    net = build_pqn_net(tuple(saved['state_dim']), int(saved['action_dim']),
                        use_layernorm=saved.get('use_layernorm', False))  # DDQN checkpoints: no key, no LN
    net.load_state_dict(saved['online_state_dict'])
    net.eval()
    return GreedyQPolicy(net, validate_actions(saved['actions']))

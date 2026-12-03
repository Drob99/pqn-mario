"""PQN Q-network: the starter MarioQNet branch, with an optional LayerNorm (PQN §3.2, §4).

Why: PQN has no target network, and its analysis (§3, Theorem 2) says LayerNorm is what keeps TD
stable without one. With use_layernorm=False the network is exactly the starter's online branch
(same layers, same parameter names), so the LayerNorm ablation changes nothing else.
"""
import torch
from torch import nn

from ddqn import QBranch  # starter: CNN features + one-hot previous action -> head


class ChannelLayerNorm(nn.Module):
    """LayerNorm over the channels at each pixel. (B, C, H, W) -> (B, C, H, W).

    Why not nn.LayerNorm([C, H, W]): the authors' flax LayerNorm normalises only the last axis of
    their channels-last tensors (purejaxql pqn_atari.py l.46-64; flax default reduction_axes=-1).
    """

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=1e-6)  # flax's default epsilon

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def _norm(layer: nn.Module, use_layernorm: bool) -> list[nn.Module]:
    return [layer] if use_layernorm else []


VALID_PLACEMENTS = {'all', 'none', 'dense', 'conv'}


def resolve_placement(use_layernorm: bool, placement: str | None) -> str:
    """Resolve the legacy flag and explicit placement; explicit placement wins."""
    if placement is not None:
        if placement not in VALID_PLACEMENTS:
            raise ValueError(f'Invalid LayerNorm placement {placement!r}; expected one of {sorted(VALID_PLACEMENTS)}')
        return placement
    return 'all' if use_layernorm else 'none'


def build_cnn(in_channels: int, use_layernorm: bool, placement: str | None = None) -> nn.Sequential:
    """Starter MarioQNet._build_cnn; LayerNorm after each conv, before the ReLU (authors' l.46, 55, 64)."""
    resolved = resolve_placement(use_layernorm, placement)
    conv_ln = resolved in ('all', 'conv')
    return nn.Sequential(
        nn.Conv2d(in_channels, 64, kernel_size=8, stride=4), *_norm(ChannelLayerNorm(64), conv_ln), nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=4, stride=2), *_norm(ChannelLayerNorm(64), conv_ln), nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=2, stride=1), *_norm(ChannelLayerNorm(64), conv_ln), nn.ReLU(),
        nn.Flatten(),
    )


def build_head(in_features: int, action_dim: int, use_layernorm: bool,
               placement: str | None = None) -> nn.Sequential:
    """Starter MarioQNet._build_head; LayerNorm after the 512 layer (authors' l.68), none on the output (l.88)."""
    resolved = resolve_placement(use_layernorm, placement)
    dense_ln = resolved in ('all', 'dense')
    return nn.Sequential(
        nn.Linear(in_features, 512), *_norm(nn.LayerNorm(512, eps=1e-6), dense_ln), nn.ReLU(),
        nn.Linear(512, action_dim),
    )


def build_pqn_net(input_dim: tuple[int, int, int], action_dim: int, use_layernorm: bool,
                  placement: str | None = None) -> QBranch:
    """Q-network: forward(frames (B, 4, 64, 84) uint8 or float, prev_action (B,) int64) -> Q (B, action_dim)."""
    resolved = resolve_placement(use_layernorm, placement)
    cnn = build_cnn(input_dim[0], use_layernorm, resolved)
    with torch.no_grad():
        n_features = cnn(torch.zeros(1, *input_dim)).shape[1]
    return QBranch(cnn, build_head(n_features + action_dim, action_dim, use_layernorm, resolved), action_dim)


def final_layer_l2(net: QBranch) -> torch.Tensor:
    """||w||^2 / 2 of the output layer's weights only. PQN Eq. (9) and §3.2: if l2 is needed, use it
    "initially only over the final layer weights"."""
    return 0.5 * net.head[-1].weight.pow(2).sum()

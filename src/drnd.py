"""DRND exploration bonus (Yang et al., ICML 2024, §4): N fixed random target nets and one trained predictor.

Often-seen states have been fitted by the predictor, so their bonus is small; the spread of the N
targets gives b2, a pseudo-count term (Lemma 4.3). Details the paper leaves out follow the authors'
code (github.com/yk7333/DRND, online/, commit e1ea983). Input is the newest frame only, 1 x 64 x 84.
"""
import numpy as np
import torch
from torch import nn


class RunningMeanStd:
    """Running mean/variance over batches (authors' utils.py l.38-65, parallel-variance update)."""

    def __init__(self, shape: tuple):
        self.mean, self.var, self.count = np.zeros(shape), np.ones(shape), 1e-4

    def update(self, x: np.ndarray) -> None:
        b_mean, b_var, b_count = x.mean(0), x.var(0), x.shape[0]
        delta, total = b_mean - self.mean, self.count + b_count
        self.mean = self.mean + delta * b_count / total
        self.var = (self.var * self.count + b_var * b_count + delta ** 2 * self.count * b_count / total) / total
        self.count = total


def normalise(frames: np.ndarray, rms: RunningMeanStd) -> torch.Tensor:
    """uint8 (B, 64, 84) -> float (B, 1, 64, 84): per-pixel (x - mean) / std, clipped to [-5, 5] (train.py l.160)."""
    x = ((frames[:, None].astype(np.float64) - rms.mean) / np.sqrt(rms.var)).clip(-5, 5)
    return torch.as_tensor(x, dtype=torch.float32)


def embedding_net(frame_hw: tuple[int, int], out_dim: int, predictor: bool) -> nn.Sequential:
    """3 LeakyReLU convs, then Linear to out_dim; the predictor adds two 512-unit layers (authors' model.py
    l.168-215). Orthogonal init with gain sqrt(2), zero bias."""
    convs = nn.Sequential(nn.Conv2d(1, 32, 8, 4), nn.LeakyReLU(), nn.Conv2d(32, 64, 4, 2), nn.LeakyReLU(),
                          nn.Conv2d(64, 64, 3, 1), nn.LeakyReLU(), nn.Flatten())
    n_features = convs(torch.zeros(1, 1, *frame_hw)).shape[1]
    head = ([nn.Linear(n_features, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, out_dim)]
            if predictor else [nn.Linear(n_features, out_dim)])
    net = nn.Sequential(*convs, *head)
    for m in net.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.orthogonal_(m.weight, np.sqrt(2))
            nn.init.zeros_(m.bias)
    return net


class DRND(nn.Module):
    """Predictor plus N frozen random targets. N = 1, alpha = 1 is exactly RND (§4.5)."""

    def __init__(self, num_targets: int = 10, alpha: float = 0.9, out_dim: int = 512,
                 frame_hw: tuple[int, int] = (64, 84)):  # N, alpha: Table 6; 512: model.py l.204
        super().__init__()
        self.alpha, self.num_targets = alpha, num_targets
        self.predictor = embedding_net(frame_hw, out_dim, predictor=True)
        self.targets = nn.ModuleList(embedding_net(frame_hw, out_dim, predictor=False) for _ in range(num_targets))
        self.targets.requires_grad_(False)  # "do not participate in training" (§4.2)

    def outputs(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x (B, 1, H, W) -> predictor f_theta(x) (B, D), targets f_bar_i(x) (N, B, D)."""
        return self.predictor(x), torch.stack([t(x) for t in self.targets])

    @torch.no_grad()
    def bonus(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """b1, b2, b per state, each (B,)."""
        f, targets = self.outputs(x)
        mu = targets.mean(0)               # Eq. (1)
        B2 = targets.pow(2).mean(0)        # Eq. (2)
        b1 = (f - mu).pow(2).sum(1)        # Eq. (6): ||f_theta(x) - mu(x)||^2
        if self.num_targets > 1:
            # Eq. (9) as coded (agents.py l.79): |f^2 - mu^2| and the ratio clipped to [1e-6, 1], per dim, summed
            b2 = torch.sqrt(((f.pow(2) - mu.pow(2)).abs() / (B2 - mu.pow(2))).clip(1e-6, 1)).sum(1)
        else:
            b2 = torch.zeros_like(b1)      # B2 - mu^2 = 0 for one target: b2 undefined (RND has none)
        return {'b1': b1, 'b2': b2, 'b': self.alpha * b1 + (1 - self.alpha) * b2}  # Eq. (10)

    def loss(self, x: torch.Tensor) -> torch.Tensor:
        """Eq. (3): ||f_theta(x) - c(x)||^2, c(x) = one target drawn uniformly per sample (agents.py l.109-112)."""
        f, targets = self.outputs(x)
        pick = torch.randint(self.num_targets, (x.shape[0],))
        c = targets[pick, torch.arange(x.shape[0])]
        return (f - c).pow(2).mean()

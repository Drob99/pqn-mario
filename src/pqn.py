"""PQN with lambda-returns (PQN Algorithm 1): online Q-learning from 16 parallel envs.

Why: PQN replaces DDQN's replay buffer and target network with short on-policy rollouts from
parallel envs, lambda-returns and a LayerNorm Q-network. That makes it ~11x faster per env step
than the starter DDQN (step02b cost model).
Step 03a-1 has the learner: config, lambda-returns, epsilon schedule, acting and one update.
The rollout/training loop comes in 03a-2.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from mario_env import DEVICE
from src.pqn_net import build_pqn_net, final_layer_l2


@dataclass
class PQNConfig:
    """PQN Table 5 (Atari) scaled to 16 envs; see PROJECT_LOG step02b/03a."""
    num_envs: int = 16
    num_steps: int = 32          # T: rollout length per env (NUM_STEPS)
    num_epochs: int = 2
    num_minibatches: int = 4     # 16 x 32 / 4 = 128 per minibatch: 1 gradient step per 64 env steps
    gamma: float = 0.99
    lam: float = 0.65            # lambda of the lambda-returns
    lr: float = 2.5e-4
    max_grad_norm: float = 10.0
    eps_start: float = 1.0
    eps_finish: float = 0.001
    eps_decay: float = 0.1       # fraction of the run over which epsilon decays linearly
    use_layernorm: bool = True
    l2_final: float = 0.0        # eta of PQN Eq. (9) on the final layer only; off by default
    reward_scale: float = 1.0    # rewards are multiplied by this before learning
    total_steps: int = 1_000_000  # env steps summed over all envs
    seed: int = 0
    device: str = DEVICE


def epsilon(env_steps: int, cfg: PQNConfig) -> float:
    """Linear from eps_start to eps_finish over the first eps_decay x total_steps env steps, then flat."""
    frac = min(env_steps / (cfg.eps_decay * cfg.total_steps), 1.0)
    return cfg.eps_start + frac * (cfg.eps_finish - cfg.eps_start)


def lambda_returns(rewards: torch.Tensor, next_q_max: torch.Tensor, terminals: torch.Tensor,
                   truncations: torch.Tensor, gamma: float, lam: float) -> torch.Tensor:
    """Targets R_t for one rollout, all inputs and the output of shape (T, num_envs).

    PQN §4 / Appendix B.4, computed backwards in time:
      R_{T-1} = r + gamma * max_a Q(s_T, a)                      (bootstrap at the rollout end)
      R_t     = r_t + gamma * [lam * R_{t+1} + (1 - lam) * max_a Q(s_{t+1}, a)]
      R_t     = r_t                                              if s_{t+1} is terminal
    next_q_max[t] = max_a Q(s_{t+1}, a) on the *real* next state (the final obs before an auto-reset).
    Our addition: after a truncation (the 2-1 guard) we bootstrap but do not chain into R_{t+1},
    which belongs to the next episode, i.e. lam = 0 at that step.
    """
    targets = torch.empty_like(rewards)
    next_return = next_q_max[-1]  # makes the formula give r + gamma * max Q(s_T) at t = T-1
    for t in reversed(range(rewards.shape[0])):
        chained = torch.where(truncations[t].bool(), next_q_max[t], next_return)
        bootstrap = lam * chained + (1 - lam) * next_q_max[t]
        targets[t] = rewards[t] + gamma * (1 - terminals[t].float()) * bootstrap
        next_return = targets[t]
    return targets


class PQNAgent:
    """Holds the Q-network and its optimizer. No target network, no replay buffer (PQN §4)."""

    def __init__(self, state_dim: tuple[int, int, int], action_dim: int, cfg: PQNConfig):
        self.cfg, self.state_dim, self.action_dim = cfg, state_dim, action_dim
        self.net = build_pqn_net(state_dim, action_dim, cfg.use_layernorm).to(cfg.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=cfg.lr)

    @torch.no_grad()
    def select_actions(self, obs: torch.Tensor, prev_actions: torch.Tensor, eps: float) -> torch.Tensor:
        """epsilon-greedy per env. obs (N, 4, 64, 84) uint8, prev_actions (N,) int64 -> actions (N,) int64."""
        greedy = self.net(obs, prev_actions).argmax(dim=1)
        random = torch.randint(self.action_dim, greedy.shape, device=greedy.device)
        explore = torch.rand(greedy.shape, device=greedy.device) < eps
        return torch.where(explore, random, greedy)

    @torch.no_grad()
    def max_q(self, obs: torch.Tensor, prev_actions: torch.Tensor) -> torch.Tensor:
        """max_a Q(obs, a), (B,) -- for the bootstrap terms of the lambda-returns."""
        return self.net(obs, prev_actions).max(dim=1).values

    def update(self, obs: torch.Tensor, prev_actions: torch.Tensor, actions: torch.Tensor,
               targets: torch.Tensor) -> dict:
        """num_epochs x num_minibatches gradient steps on one flattened rollout (Algorithm 1 l.11-16).

        Inputs have a leading batch dim B = T x num_envs. Returns means over the gradient steps of the
        TD loss, the gradient norm (before clipping) and |Q|, and the max |Q|.
        """
        cfg, B = self.cfg, obs.shape[0]
        logs = {'td_loss': [], 'grad_norm': [], 'q_abs_mean': [], 'q_abs_max': []}
        for _ in range(cfg.num_epochs):
            for idx in torch.randperm(B, device=obs.device).chunk(cfg.num_minibatches):
                q = self.net(obs[idx], prev_actions[idx])
                q_taken = q.gather(1, actions[idx].unsqueeze(1)).squeeze(1)
                # Algorithm 1 l.14 (authors' pqn_atari.py l.331): 0.5 * mean squared error to R^lambda
                td_loss = 0.5 * F.mse_loss(q_taken, targets[idx])
                loss = td_loss + cfg.l2_final * final_layer_l2(self.net)
                self.optimizer.zero_grad()
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
                self.optimizer.step()
                for key, value in (('td_loss', td_loss), ('grad_norm', grad_norm),
                                   ('q_abs_mean', q.abs().mean()), ('q_abs_max', q.abs().max())):
                    logs[key].append(value.detach())
        return {k: (torch.stack(v).max() if k == 'q_abs_max' else torch.stack(v).mean()).item()
                for k, v in logs.items()}

"""PQN with lambda-returns (PQN Algorithm 1): online Q-learning from 16 parallel envs.

Why: PQN replaces DDQN's replay buffer and target network with short on-policy rollouts from
parallel envs, lambda-returns and a LayerNorm Q-network. That makes it ~11x faster per env step
than the starter DDQN (step02b cost model).
Learner (03a-1): config, lambda-returns, epsilon schedule, acting and one update.
Training loop (03a-2): rollouts from src/vec_env.py, per-update and per-episode CSV logs, checkpoints.
"""
import csv
import dataclasses
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F

from agent import ACTIONS  # starter action set, as in the baseline
from mario_env import DEVICE, StageTracker, seed_everything
from src.pqn_net import build_pqn_net, final_layer_l2
from src.runinfo import REPO_ROOT, git_commit, machine_info, write_json
from src.vec_env import make_vec_env, real_info, real_next_obs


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
    max_grad_norm: float | None = 10.0  # None: no clipping (step07b stress test); the norm is still logged
    eps_start: float = 1.0
    eps_finish: float = 0.001
    eps_decay: float = 0.1       # fraction of the run over which epsilon decays linearly
    eps_decay_steps: int = 0     # if > 0: decay over this many env steps instead (absolute; step07)
    use_layernorm: bool = True
    l2_final: float = 0.0        # eta of PQN Eq. (9) on the final layer only; off by default
    reward_scale: float = 1.0    # rewards are multiplied by this before learning
    total_steps: int = 1_000_000  # env steps summed over all envs
    seed: int = 0
    device: str = DEVICE
    experiment: str = 'pqn_smoke'  # logs go to runs/<experiment>/<seed>/
    start: str = '1-1'
    checkpoint_every: int = 250_000  # env steps
    r_max_raw: float = 12.0          # largest per-step reward seen in step 01 (raw units), for the |Q| bound
    lam_schedule: tuple[tuple[int, float], ...] = ()  # (env step, lambda) knots after (0, lam)
    lam_interpolation: Literal['linear', 'cosine'] = 'linear'
    lam_normal: tuple[float, float, float, int] | None = None  # mean, initial std, final std, decay steps

    def __post_init__(self) -> None:
        if self.lam_interpolation not in ('linear', 'cosine'):
            raise ValueError('lam_interpolation must be linear or cosine')
        previous_step = 0
        for step, value in self.lam_schedule:
            if step <= previous_step or not 0.0 <= value <= 1.0:
                raise ValueError('lam_schedule needs increasing positive steps and values in [0, 1]')
            previous_step = step
        if self.lam_normal is not None:
            mean, initial_std, final_std, decay_steps = self.lam_normal
            if self.lam_schedule or not (0.0 <= self.lam <= 1.0 and 0.0 < mean < 1.0
                                         and 0.0 < final_std <= initial_std <= 1.0 and decay_steps > 0):
                raise ValueError('lam_normal needs a valid starting lambda, a mean in (0, 1), '
                                 'positive standard deviations in decreasing order, and positive decay steps')


def epsilon(env_steps: int, cfg: PQNConfig) -> float:
    """Linear from eps_start to eps_finish over the first eps_decay_steps env steps (or, if that is 0,
    eps_decay x total_steps), then flat. Absolute steps keep the schedule fixed when the budget changes."""
    decay_steps = cfg.eps_decay_steps or cfg.eps_decay * cfg.total_steps
    frac = min(env_steps / decay_steps, 1.0)
    return cfg.eps_start + frac * (cfg.eps_finish - cfg.eps_start)


def lambda_at_step(env_steps: int, cfg: PQNConfig) -> float:
    """Interpolate from cfg.lam at step 0 and hold the last value after the final knot."""
    start_step, start_value = 0, cfg.lam
    for end_step, end_value in cfg.lam_schedule:
        if env_steps < end_step:
            progress = (env_steps - start_step) / (end_step - start_step)
            if cfg.lam_interpolation == 'cosine':
                progress = 0.5 * (1.0 - math.cos(math.pi * progress))
            return start_value + progress * (end_value - start_value)
        start_step, start_value = end_step, end_value
    return start_value


def rollout_lambda(env_steps: int, cfg: PQNConfig, rng: random.Random) -> float:
    """Use the scheduled value or draw one bounded normal value for the entire rollout."""
    if cfg.lam_normal is None or env_steps == 0:
        return lambda_at_step(env_steps, cfg)
    mean, initial_std, final_std, decay_steps = cfg.lam_normal
    progress = min(env_steps / decay_steps, 1.0)
    std = initial_std + progress * (final_std - initial_std)
    # Symmetric truncation keeps the distribution centered at mean and lambda in [0, 1].
    limit = min(mean, 1.0 - mean)
    offset = rng.gauss(0.0, std)
    while abs(offset) > limit:
        offset = rng.gauss(0.0, std)
    return mean + offset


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
                # max_norm = inf never rescales, but still returns the pre-clip norm for the log
                max_norm = math.inf if cfg.max_grad_norm is None else cfg.max_grad_norm
                grad_norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm)
                self.optimizer.step()
                for key, value in (('td_loss', td_loss), ('grad_norm', grad_norm),
                                   ('q_abs_mean', q.abs().mean()), ('q_abs_max', q.abs().max())):
                    logs[key].append(value.detach())
        return {k: (torch.stack(v).max() if k == 'q_abs_max' else torch.stack(v).mean()).item()
                for k, v in logs.items()}


def q_bound_raw(cfg: PQNConfig) -> float:
    """r_max / (1 - gamma) in raw reward units: no return can exceed sum_k gamma^k r_max. The one-off
    +500 per stage cleared is not included (see the 03a-3 walkthrough)."""
    return cfg.r_max_raw / (1 - cfg.gamma)


def transition_flags(terminated: np.ndarray, truncated: np.ndarray, life_lost: np.ndarray) -> tuple:
    """(terminal, truncation) for learning. A lost life is terminal, as in starter/train.py l.57-58;
    a truncation (2-1 guard) that is not also terminal is bootstrapped."""
    terminal = terminated | life_lost
    return terminal, truncated & ~terminal


class EpisodeLog:
    """Episode statistics per env; one CSV row per finished episode. Shared with scripts/ddqn_ref.py."""

    FIELDS = ('env_steps', 'env', 'return', 'length', 'lives_lost', 'max_x', 'furthest_stage',
              'stages_cleared', 'end')
    INFO_KEYS = ('world', 'stage', 'x_pos', 'flag_get', 'held_out_guard', 'killed_by_stall', 'lives')

    def __init__(self, path: Path, num_envs: int):
        self.file = open(path, 'w', newline='')
        self.writer = csv.DictWriter(self.file, self.FIELDS)
        self.writer.writeheader()
        self.trackers = [None] * num_envs
        self.returns, self.lengths, self.lives_lost = (np.zeros(num_envs) for _ in range(3))
        self.end_counts = {'2-1_guard': 0, 'stall_kill': 0, 'game_over': 0, 'other': 0}

    def start(self, i: int, info: dict) -> None:
        """A new episode begins in env i; info is its reset info."""
        self.trackers[i] = StageTracker({'world': info['world'], 'stage': info['stage']})
        self.returns[i] = self.lengths[i] = self.lives_lost[i] = 0

    def record(self, i: int, raw_reward: float, info: dict, done: bool, life_lost: bool, env_steps: int) -> None:
        """One step of env i. info is that step's info (for a final step: the final info)."""
        self.returns[i] += raw_reward
        self.lengths[i] += 1
        self.lives_lost[i] += life_lost
        t = self.trackers[i]
        t.update(info)
        if not done:
            return
        end = ('2-1_guard' if info.get('held_out_guard') else 'stall_kill' if info.get('killed_by_stall')
               else 'game_over' if info.get('lives') == 255 else 'other')
        self.end_counts[end] += 1
        self.writer.writerow({'env_steps': env_steps, 'env': i, 'return': self.returns[i],
                              'length': int(self.lengths[i]), 'lives_lost': int(self.lives_lost[i]),
                              'max_x': t.max_x, 'furthest_stage': t.stage_name(),
                              'stages_cleared': t.cleared, 'end': end})
        self.file.flush()

    def step(self, raw_reward, infos, done, life_lost, env_steps) -> None:
        """One vector step: real_info picks the finished step's info from final_info where done."""
        step_info = {k: real_info(infos, k, done) for k in self.INFO_KEYS}
        for i in range(len(self.trackers)):
            self.record(i, raw_reward[i], {k: v[i] for k, v in step_info.items()}, done[i], life_lost[i], env_steps)
            if done[i]:
                self.start(i, {k: infos[k][i] for k in ('world', 'stage')})  # obs[i] is already the next episode


def collect_rollout(envs, agent: PQNAgent, state: dict, episodes: EpisodeLog, env_steps: int) -> dict:
    """num_steps vector steps (Algorithm 1 l.4-8). state = {'obs', 'prev'} carries over between rollouts.
    Returns tensors of shape (T, num_envs, ...) on the agent's device."""
    cfg, dev = agent.cfg, agent.cfg.device
    keys = ('obs', 'prev', 'action', 'reward', 'terminal', 'truncation', 'next_obs')
    roll = {k: [] for k in keys}
    for _ in range(cfg.num_steps):
        obs_t = torch.as_tensor(state['obs'], device=dev)
        action = agent.select_actions(obs_t, torch.as_tensor(state['prev'], device=dev),
                                      epsilon(env_steps, cfg)).cpu().numpy()
        obs, reward, terminated, truncated, infos = envs.step(action)
        done = terminated | truncated
        life_lost = real_info(infos, 'life_lost', done, default=False).astype(bool)
        terminal, truncation = transition_flags(terminated, truncated, life_lost)
        env_steps += cfg.num_envs
        episodes.step(reward, infos, done, life_lost, env_steps)
        for k, v in zip(keys, (state['obs'], state['prev'], action, cfg.reward_scale * reward, terminal,
                               truncation, real_next_obs(obs, terminated, truncated, infos))):
            roll[k].append(v)
        # Starter train.py: prev_action = action, reset to 0 (NOOP) when a new episode starts.
        state['obs'], state['prev'] = obs, np.where(done, 0, action)
    return {k: torch.as_tensor(np.stack(v), device=dev) for k, v in roll.items()}


def save_checkpoint(agent: PQNAgent, path: Path) -> None:
    """Starter save_policy's fields, plus what is needed to rebuild the PQN network."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dim': tuple(agent.state_dim), 'action_dim': agent.action_dim, 'actions': ACTIONS,
                'agent_cfg': dataclasses.asdict(agent.cfg), 'online_state_dict': agent.net.state_dict(),
                'use_layernorm': agent.cfg.use_layernorm, 'reward_scale': agent.cfg.reward_scale}, path)


def load_checkpoint(path: Path, device: str = 'cpu') -> PQNAgent:
    saved = torch.load(path, map_location=device, weights_only=True)
    agent = PQNAgent(tuple(saved['state_dim']), saved['action_dim'],
                     PQNConfig(**dict(saved['agent_cfg'], device=device)))
    agent.net.load_state_dict(saved['online_state_dict'])
    return agent


def train_pqn(cfg: PQNConfig) -> dict:
    """Run PQN for cfg.total_steps env steps; log to runs/<experiment>/<seed>/; return the summary."""
    run_dir = REPO_ROOT / 'runs' / cfg.experiment / str(cfg.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    commit = git_commit()  # at the start: the code that actually runs (commits may land during a run)
    seed_everything(cfg.seed)
    lambda_rng = random.Random(cfg.seed)
    agent, envs = PQNAgent((4, 64, 84), len(ACTIONS), cfg), make_vec_env(cfg.num_envs, cfg.start, seed=cfg.seed)
    obs, infos = envs.reset(seed=cfg.seed)
    state, episodes = {'obs': obs, 'prev': np.zeros(cfg.num_envs, np.int64)}, EpisodeLog(run_dir / 'episodes.csv', cfg.num_envs)
    for i in range(cfg.num_envs):
        episodes.start(i, {k: infos[k][i] for k in ('world', 'stage')})
    update_file = open(run_dir / 'updates.csv', 'w', newline='')
    writer, env_steps, q0, t0, stopped_at = None, 0, None, time.perf_counter(), None
    while env_steps < cfg.total_steps:
        lam = rollout_lambda(env_steps, cfg, lambda_rng)
        r = collect_rollout(envs, agent, state, episodes, env_steps)
        env_steps += r['action'].numel()
        T, N = r['action'].shape
        flat = lambda x: x.reshape(T * N, *x.shape[2:])
        next_q_max = agent.max_q(flat(r['next_obs']), flat(r['action'])).view(T, N)  # prev action of s' is a
        targets = lambda_returns(r['reward'].float(), next_q_max, r['terminal'], r['truncation'], cfg.gamma, lam)
        logs = agent.update(flat(r['obs']), flat(r['prev']), flat(r['action']), flat(targets))
        q0 = q0 or logs['q_abs_max']
        row = {'env_steps': env_steps, **logs, 'q_abs_max_ratio': logs['q_abs_max'] / q0,
               'q_abs_max_raw': logs['q_abs_max'] / cfg.reward_scale, 'q_bound_raw': q_bound_raw(cfg),
               'epsilon': epsilon(env_steps, cfg), 'steps_per_s': env_steps / (time.perf_counter() - t0),
               'lambda': lam}
        if writer is None:  # the columns are known after the first update
            writer = csv.DictWriter(update_file, list(row))
            writer.writeheader()
        writer.writerow(row)
        update_file.flush()
        if not all(math.isfinite(v) for v in logs.values()):  # diverged: a result to record, not a crash
            stopped_at = env_steps
            print(f'non-finite update at {env_steps} env steps: {logs}; stopping', flush=True)
            break
        if env_steps % cfg.checkpoint_every < T * N:
            save_checkpoint(agent, run_dir / 'checkpoints' / f'step_{env_steps:08d}.pt')
    envs.close()
    if stopped_at is None:  # a diverged network is not worth saving
        save_checkpoint(agent, run_dir / 'checkpoints' / 'final.pt')
    wall = time.perf_counter() - t0
    summary = {'config': dataclasses.asdict(cfg), 'git_commit': commit, 'seed': cfg.seed, **machine_info(),
               'total_env_steps': env_steps, 'episode_end_counts': episodes.end_counts,
               'guard_events': episodes.end_counts['2-1_guard'], 'q_bound_raw': q_bound_raw(cfg),
               'stopped_nonfinite_at': stopped_at,
               'wall_clock_s': round(wall, 1),
               'steps_per_s': round(env_steps / wall, 1),
               'peak_gpu_memory_bytes': torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None}
    write_json(run_dir / 'summary.json', summary)
    return summary

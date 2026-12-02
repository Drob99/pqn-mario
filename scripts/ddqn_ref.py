"""DDQN reference run: the unchanged starter train_agent from scratch, with PQN's episode log and 2-1 guard.

Why: the PQN smoke runs need a baseline at the same budget, logged in the same episodes.csv format.
As in step 02a we change only module attributes of starter/train.py. train.make_env is swapped
for a version wrapped with LifeInfo, HeldOutGuard and an episode logger. Starter evaluation is off
(EVAL_EVERY > budget): its play_game goes on past 1-4, into the held-out 2-1.

Run (GPU node): source scripts/env.sh && python scripts/ddqn_ref.py --total-env-steps 1000000
Supplementary gamma = 0.99 baseline (step 11c): add --gamma 0.99 --experiment ddqn_g099
"""
import argparse
import dataclasses
import time

import gymnasium as gym
import torch

import train  # starter/train.py
from mario_env import make_env, seed_everything
from src.pqn import EpisodeLog
from src.runinfo import REPO_ROOT, git_commit, machine_info, write_json
from src.vec_env import HeldOutGuard, LifeInfo


class LoggedEpisodes(gym.Wrapper):
    """Feeds every step of a single env to EpisodeLog (same CSV as PQN). Counts env steps."""

    def __init__(self, env: gym.Env, log: EpisodeLog):
        super().__init__(env)
        self.log, self.env_steps = log, 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.log.start(0, info)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.env_steps += 1
        # Explore-Go runs (ddqn_explore_go.py) also count exploration steps; log the counted total there.
        counted = self.env.counted() if hasattr(self.env, 'counted') else self.env_steps
        self.log.record(0, reward, info, terminated or truncated, info['life_lost'], counted)
        return obs, reward, terminated, truncated, info


def configure_starter(total_steps: int, seed: int, run_dir,
                      gamma: float | None = None) -> tuple[train.AgentConfig, list]:
    """Baseline from scratch (CLAUDE.md); returns the agent config and the list that will hold the env.
    gamma=None keeps the starter's 0.9 (official ddqn); a value replaces only gamma (step 11c: ddqn_g099, §k)."""
    train.INIT, train.SEED, train.TOTAL_STEPS = None, seed, total_steps
    train.OUT_DIR = run_dir / 'checkpoints'
    train.EVAL_EVERY = total_steps + 1      # no starter evaluation (it would reach 2-1)
    train.SNAPSHOT_EVERY = 250_000
    built = []

    def guarded_logged_env(**kwargs):  # same signature as starter make_env, as train_agent calls it
        env = LoggedEpisodes(HeldOutGuard(LifeInfo(make_env(**kwargs))), EpisodeLog(run_dir / 'episodes.csv', 1))
        built.append(env)
        return env

    train.make_env = guarded_logged_env
    overrides = {'eps_start': 1.0} | ({} if gamma is None else {'gamma': gamma})
    return dataclasses.replace(train.CONFIG, **overrides), built


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--total-env-steps', type=int, default=1_000_000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--experiment', default='ddqn_ref')
    p.add_argument('--gamma', type=float, default=None, help="default: the starter's 0.9")
    args = p.parse_args()
    run_dir = REPO_ROOT / 'runs' / args.experiment / str(args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg, built = configure_starter(args.total_env_steps, args.seed, run_dir, args.gamma)
    seed_everything(args.seed)
    commit = git_commit()  # at the start: the code that actually runs (commits may land during a run)
    t0 = time.perf_counter()
    agent, actions, _ = train.train_agent(cfg, args.total_env_steps)
    wall = time.perf_counter() - t0
    train.save_policy(agent, train.OUT_DIR / 'final.pt', actions)
    log = built[0].log
    summary = {'config': dataclasses.asdict(cfg), 'git_commit': commit, 'seed': args.seed, **machine_info(),
               'total_env_steps': built[0].env_steps, 'episode_end_counts': log.end_counts,
               'guard_events': log.end_counts['2-1_guard'], 'wall_clock_s': round(wall, 1),
               'steps_per_s': round(built[0].env_steps / wall, 1),
               'peak_gpu_memory_bytes': torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None}
    write_json(run_dir / 'summary.json', summary)
    print({k: summary[k] for k in ('total_env_steps', 'steps_per_s', 'guard_events', 'episode_end_counts')})


if __name__ == '__main__':
    main()

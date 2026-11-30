"""DDQN + Explore-Go (step 06a): the unchanged starter train_agent, with an exploration phase at every reset.

Why: Explore-Go's claim is generalisation to unreachable contexts. We test it on DDQN (the method
must sit on the baseline) with the paper's simplest pure-exploration policy (uniform random, App. F.1
and App. C) and K = 136 (step 02b/05). Exploration steps count in the budget (Omar, step02b): training
stops when agent steps + exploration-phase steps reach the budget. train_agent has no such stop,
so a wrapper raises BudgetReached and this script catches it and saves the policy.
As in ddqn_ref.py, only module attributes of starter/train.py change (make_env, DDQNAgent).

Run (GPU node): source scripts/env.sh && python scripts/ddqn_explore_go.py --seed 0
"""
import argparse
import dataclasses
import time

import gymnasium as gym
import torch

import train  # starter/train.py
from ddqn import DDQNAgent  # starter
from mario_env import make_env, seed_everything
from scripts.ddqn_ref import LoggedEpisodes
from src.explore_go import ExploreGo, uniform_policy
from src.pqn import EpisodeLog
from src.runinfo import REPO_ROOT, git_commit, machine_info, write_json
from src.vec_env import HeldOutGuard, LifeInfo


class BudgetReached(Exception):
    """Raised when agent steps + exploration-phase steps reach the counted budget."""


class CountedBudget(gym.Wrapper):
    """Counts agent steps and exploration-phase steps (from ExploreGo's reset info); stops at the budget."""

    def __init__(self, env: gym.Env, budget: int):
        super().__init__(env)
        self.budget, self.agent_steps, self.phase_steps, self.discarded = budget, 0, 0, {}

    def counted(self) -> int:
        return self.agent_steps + self.phase_steps

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.phase_steps += info['explore_go']['phase_steps']
        for cause in info['explore_go']['discarded']:
            self.discarded[cause] = self.discarded.get(cause, 0) + 1
        if self.counted() >= self.budget:
            raise BudgetReached
        return obs, info

    def step(self, action):
        out = self.env.step(action)
        self.agent_steps += 1
        if self.counted() >= self.budget:
            raise BudgetReached
        return out


def configure_starter(budget: int, seed: int, K: int, run_dir) -> tuple[train.AgentConfig, dict]:
    """Baseline from scratch, starter evaluation off; returns the agent config and a dict that will hold
    the envs and the agent (train_agent keeps them local, but we must save the agent on BudgetReached).
    Wrapping: LoggedEpisodes(CountedBudget(ExploreGo(HeldOutGuard(LifeInfo(make_env)))));
    episodes.csv's env_steps column is the counted total (agent + exploration)."""
    train.INIT, train.SEED, train.TOTAL_STEPS = None, seed, 10 * budget  # the budget wrapper stops it first
    train.OUT_DIR, train.EVAL_EVERY, train.SNAPSHOT_EVERY = run_dir / 'checkpoints', 10 * budget, 250_000
    held = {}

    def explore_go_env(**kwargs):  # same signature as starter make_env
        explore = ExploreGo(HeldOutGuard(LifeInfo(make_env(**kwargs))), K, uniform_policy, seed)
        held['budget'] = CountedBudget(explore, budget)
        held['env'] = LoggedEpisodes(held['budget'], EpisodeLog(run_dir / 'episodes.csv', 1))
        return held['env']

    def recorded_agent(*args, **kwargs):  # the starter's DDQNAgent, kept so it can be saved
        held['agent'] = DDQNAgent(*args, **kwargs)
        return held['agent']

    train.make_env, train.DDQNAgent = explore_go_env, recorded_agent
    return dataclasses.replace(train.CONFIG, eps_start=1.0), held


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--budget', type=int, default=1_000_000, help='counted env steps: agent + exploration phase')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--K', type=int, default=136)
    p.add_argument('--experiment', default='ddqn_explore_go')
    args = p.parse_args()
    run_dir = REPO_ROOT / 'runs' / args.experiment / str(args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg, held = configure_starter(args.budget, args.seed, args.K, run_dir)
    seed_everything(args.seed)
    t0 = time.perf_counter()
    try:
        train.train_agent(cfg, train.TOTAL_STEPS)
    except BudgetReached:
        pass
    wall, env, log = time.perf_counter() - t0, held['budget'], held['env'].log
    train.save_policy(held['agent'], train.OUT_DIR / 'final.pt')
    summary = {'config': dataclasses.asdict(cfg), 'git_commit': git_commit(), 'seed': args.seed, **machine_info(),
               'explore_go': {'K': args.K, 'policy': 'uniform'}, 'total_env_steps': env.counted(),
               'agent_env_steps': env.agent_steps, 'exploration_env_steps': env.phase_steps,
               'discarded_phases': env.discarded, 'episode_end_counts': log.end_counts,
               'guard_events': log.end_counts['2-1_guard'], 'wall_clock_s': round(wall, 1),
               'steps_per_s': round(env.counted() / wall, 1),
               'peak_gpu_memory_bytes': torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None}
    write_json(run_dir / 'summary.json', summary)
    print({k: summary[k] for k in ('total_env_steps', 'agent_env_steps', 'exploration_env_steps', 'steps_per_s')})


if __name__ == '__main__':
    main()

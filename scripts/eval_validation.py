"""Explore-Go generalisation check (step 06a): DDQN vs DDQN + Explore-Go on the validation stage V = 3-1.

Why: Explore-Go claims better generalisation to contexts unreachable in training. Training never
reaches world 3 (the 2-1 guard ends every episode entering world 2), so 3-1 is unreachable, and it
is not the held-out 2-1 (PROJECT_LOG step06a, fixed before any result). The emulator is deterministic,
so a greedy policy would replay one episode; epsilon = 0.05 gives a spread over episodes_per_stage
episodes. 1-1 (the training stage) is evaluated the same way for reference.

Run (CPU node, after the training jobs): source scripts/env.sh && python scripts/eval_validation.py
"""
import json
from dataclasses import asdict, dataclass

import numpy as np

from agent import load_agent  # starter
from mario_env import make_env, run_game
from src.runinfo import REPO_ROOT, git_commit, machine_info

CHECKPOINTS = {  # condition/seed -> final checkpoint
    'ddqn/0': 'runs/ddqn_ref/0/checkpoints/final.pt',
    'ddqn/1': 'runs/ddqn_ref/1/checkpoints/final.pt',
    'ddqn_explore_go/0': 'runs/ddqn_explore_go/0/checkpoints/final.pt',
    'ddqn_explore_go/1': 'runs/ddqn_explore_go/1/checkpoints/final.pt',
}


@dataclass(frozen=True)
class EvalConfig:
    stages: tuple = ('3-1', '1-1')   # validation stage V, then the training stage
    episodes_per_stage: int = 20
    epsilon: float = 0.05
    seed: int = 0


class EpsilonGreedy:
    """Starter policy interface; the previous action given to the network is the action actually taken."""

    def __init__(self, agent, n_actions: int, epsilon: float, rng: np.random.Generator):
        self.agent, self.n, self.eps, self.rng, self.prev = agent, n_actions, epsilon, rng, 0

    def reset(self):
        self.prev = 0

    def act(self, obs):
        greedy = self.agent.select_action(obs, self.prev, step=0, exploit_only=True)
        self.prev = int(self.rng.integers(self.n)) if self.rng.random() < self.eps else greedy
        return self.prev


def evaluate(path: str, cfg: EvalConfig) -> dict:
    agent, actions = load_agent(REPO_ROOT / path)
    agent.net.eval()
    rng, out = np.random.default_rng(cfg.seed), {}
    for stage in cfg.stages:
        env = make_env(start=stage, one_stage=True, shaped=False, actions=actions)  # ends at the flag or a death
        games = [run_game(env, EpsilonGreedy(agent, len(actions), cfg.epsilon, rng), actions)
                 for _ in range(cfg.episodes_per_stage)]
        env.close()
        max_x = np.array([g['max_x'] for g in games])
        out[stage] = {'max_x_mean': float(max_x.mean()), 'max_x_std': float(max_x.std()),
                      'max_x_min': int(max_x.min()), 'max_x_max': int(max_x.max()),
                      'completion_rate': float(np.mean([g['stages_cleared'] >= 1 for g in games])),
                      'max_x': max_x.tolist()}
    return out


def main() -> None:
    cfg = EvalConfig()
    results = {}
    for run, path in CHECKPOINTS.items():
        if not (REPO_ROOT / path).exists():
            print('missing', path)
            continue
        results[run] = evaluate(path, cfg)
        print(run, {s: {k: v for k, v in r.items() if k != 'max_x'} for s, r in results[run].items()}, flush=True)
    out = {'config': asdict(cfg), 'git_commit': git_commit(), **machine_info(), 'results': results}
    (REPO_ROOT / 'results' / 'smoke' / 'eval_validation.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()

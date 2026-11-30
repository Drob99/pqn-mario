"""Explore-Go's pure-exploration phase as a gymnasium wrapper (Explore-Go §4, Algorithm 1, App. H).

Why: Explore-Go changes only where training episodes start. Each episode begins with k ~ Uniform{0..K}
steps of a pure-exploration policy, and the agent starts from wherever that phase ends. Doing the
phase inside reset() means the learner never receives a phase transition: Algorithm 1 adds only
post-phase transitions to D (and App. D shows that adding them hurts). The phase steps are still
reported in info, because under our accounting they count towards the step budget B (PROJECT_LOG step02b).
Wrap the guarded env, HeldOutGuard(LifeInfo(make_env(...))), so a lost life is visible during the phase.
"""
from collections.abc import Callable

import gymnasium as gym
import numpy as np

from mario_env import COURSE_MOVEMENT

Policy = Callable[[np.ndarray, np.random.Generator], int]  # (obs, rng) -> action index


def uniform_policy(obs: np.ndarray, rng: np.random.Generator) -> int:
    """epsilon = 1: uniform over the 8 COURSE_MOVEMENT actions, as the paper uses in App. C (DMC) and F.1."""
    return int(rng.integers(len(COURSE_MOVEMENT)))


# Adaptation to Mario, not from the paper: the 4 actions that hold 'right' get 3x the weight of the
# other 4, so P(any right action) = 0.75 instead of 0.5. Progress in Mario means moving right, and the
# shaped env's stall kill ends an episode after 15 steps without x progress.
RIGHT_BIASED_PROBS = np.array([3.0 if 'right' in a else 1.0 for a in COURSE_MOVEMENT])
RIGHT_BIASED_PROBS /= RIGHT_BIASED_PROBS.sum()


def right_biased_policy(obs: np.ndarray, rng: np.random.Generator) -> int:
    return int(rng.choice(len(COURSE_MOVEMENT), p=RIGHT_BIASED_PROBS))


class ExploreGo(gym.Wrapper):
    """reset() = reset + k pure-exploration steps, k ~ Uniform{0..K}; returns the state reached.

    If the phase loses a life, is stall-killed, ends the game or hits the 2-1 guard, the phase is
    discarded: the env resets and k is redrawn. Discarded steps still count as env steps.
    reset's info['explore_go'] = {'k', 'phase_steps' (all steps spent in this reset, incl. discarded),
    'discarded': list of causes}. The agent's previous action at the start state is 0 (NOOP), as at any
    episode start; this wrapper does not track it.
    """

    def __init__(self, env: gym.Env, K: int, policy: Policy, seed: int = 0):
        super().__init__(env)
        self.K, self.policy, self.rng = K, policy, np.random.default_rng(seed)

    def reset(self, **kwargs):
        phase_steps, discarded = 0, []
        while True:
            obs, info = self.env.reset(**kwargs)
            k, cause = int(self.rng.integers(self.K + 1)), None  # Algorithm 1: k <- Uniform(0, K)
            for _ in range(k):
                obs, _, terminated, truncated, info = self.env.step(self.policy(obs, self.rng))
                phase_steps += 1
                cause = phase_end_cause(terminated, truncated, info)
                if cause:
                    break
            if cause is None:
                break
            discarded.append(cause)
        info['explore_go'] = {'k': k, 'phase_steps': phase_steps, 'discarded': discarded}
        return obs, info


def phase_end_cause(terminated: bool, truncated: bool, info: dict) -> str | None:
    """Why a phase step ended the phase, or None. Same labels as src/pqn.py EpisodeLog, plus life_lost."""
    if info.get('killed_by_stall'):
        return 'stall_kill'
    if info.get('lives') == 255:
        return 'game_over'
    if info.get('held_out_guard'):
        return '2-1_guard'
    if info.get('life_lost'):
        return 'life_lost'
    return 'other' if terminated or truncated else None

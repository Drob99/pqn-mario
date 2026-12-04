"""Many starter Mario games stepped in parallel, one CPU worker process each, as PQN and DRND collect data.

The game, reward and observations are unchanged. The wrappers below report lost lives from inside the
worker and undo SAME_STEP auto-reset, so no transition joins two episodes (scripts/test_vec_env.py).
"""
import gymnasium as gym
import numpy as np
from gymnasium.vector import AsyncVectorEnv, AutoresetMode, SyncVectorEnv

from mario_env import current_life, make_env

# Worker processes are started with "forkserver", not Linux's default "fork": forking a parent
# that has already initialised CUDA (as a trainer will) is unsafe.
MP_CONTEXT = "forkserver"


class LifeInfo(gym.Wrapper):
    """Adds info['lives'] (emulator life counter) and info['life_lost'] (bool), read inside the worker.

    The parent process has no emulator to call current_life() on, and info['life'] can be one step late.
    """

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        info['lives'] = current_life(self.env)
        info['life_lost'] = False
        return obs, info

    def step(self, action):
        life_before = current_life(self.env)
        obs, reward, terminated, truncated, info = self.env.step(action)
        life_after = current_life(self.env)
        info['lives'] = life_after
        # Same rule as starter/train.py: the counter drops, or wraps from 0 to 255 at game over.
        info['life_lost'] = life_after != life_before and (life_after == 255 or life_after < life_before)
        return obs, reward, terminated, truncated, info


class HeldOutGuard(gym.Wrapper):
    """Truncates an episode when it enters the held-out stage (default 2-1) and sets info['held_out_guard'].

    Training must never see the evaluation level; truncation, not termination, so the learner may still bootstrap.
    """

    def __init__(self, env: gym.Env, held_out: tuple[int, int] = (2, 1)):
        super().__init__(env)
        self.held_out = held_out

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info['held_out_guard'] = (int(info['world']), int(info['stage'])) == self.held_out and not terminated
        return obs, reward, terminated, truncated or info['held_out_guard'], info


def make_vec_env(num_envs: int, start: str = '1-1', one_stage: bool = False, actions=None,
                 seed: int = 0) -> gym.vector.VectorEnv:
    """num_envs games HeldOutGuard(LifeInfo(make_env(...))) with SAME_STEP auto-reset (sync if num_envs == 1).

    Observations uint8 (num_envs, 4, 64, 84); rewards and flags (num_envs,). The emulator is deterministic,
    so `seed` seeds only envs.action_space; pass it to envs.reset(seed=seed) too.
    """
    def make_one():
        return HeldOutGuard(LifeInfo(make_env(start=start, one_stage=one_stage, actions=actions)))

    env_fns = [make_one] * num_envs
    if num_envs == 1:
        envs = SyncVectorEnv(env_fns, autoreset_mode=AutoresetMode.SAME_STEP)
    else:
        envs = AsyncVectorEnv(env_fns, autoreset_mode=AutoresetMode.SAME_STEP, context=MP_CONTEXT)
    envs.action_space.seed(seed)
    return envs


def real_next_obs(obs: np.ndarray, terminated: np.ndarray, truncated: np.ndarray,
                  infos: dict) -> np.ndarray:
    """The real next state s', (num_envs, 4, 64, 84): infos['final_obs'][i] where env i just finished,
    since obs[i] there already starts the next episode."""
    next_obs = obs.copy()
    for i in np.flatnonzero(np.logical_or(terminated, truncated)):
        next_obs[i] = infos['final_obs'][i]
    return next_obs


def real_info(infos: dict, key: str, done: np.ndarray, default=0) -> np.ndarray:
    """info[key] of the step each env just took, (num_envs,), taken from infos['final_info'] where the env
    finished; `default` where gymnasium's mask infos['_' + key] says the key is absent."""
    values = []
    for i, finished in enumerate(done):
        source = infos['final_info'] if finished else infos
        present = key in source and source['_' + key][i]
        values.append(source[key][i] if present else default)
    return np.array(values)

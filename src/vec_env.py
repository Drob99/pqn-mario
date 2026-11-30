"""Many Mario games stepped in parallel, for training.

Why this module exists: all three candidate papers collect experience from many environments at
once (PQN Table 5: 128 envs; DRND Appendix D, Table 6: M = 128). The NES emulator runs on the CPU,
so we run one starter `make_env(...)` game per worker process (gymnasium AsyncVectorEnv) and step
them together. Nothing here changes the game, the reward or the observations: it only wraps the
starter environment.

Two details matter for correctness (both checked in scripts/test_vec_env.py):

1. Lost lives. starter/train.py stores a lost life as a terminal transition and detects it with
   current_life(env), which reads the emulator object. The parent process of an AsyncVectorEnv has
   no emulator object. info['life'] exists, but on some deaths it still shows the life count of the
   frame that triggered the death (one step late). So LifeInfo reads current_life(env) inside the
   worker and puts the result in info.

2. Auto-reset. We use gymnasium's SAME_STEP mode (https://farama.org/Vector-Autoreset-Mode): when a
   game ends, step() already returns the first observation of the next episode, and the true last
   observation is in infos['final_obs']. real_next_obs() swaps it back in, so a stored transition
   never pairs the end of one episode with the start of the next.
"""
import gymnasium as gym
import numpy as np
from gymnasium.vector import AsyncVectorEnv, AutoresetMode, SyncVectorEnv

from mario_env import current_life, make_env

# Worker processes are started with "forkserver", not Linux's default "fork": forking a parent
# that has already initialised CUDA (as a trainer will) is unsafe.
MP_CONTEXT = "forkserver"


class LifeInfo(gym.Wrapper):
    """Adds info['lives'] (emulator life counter after the step) and info['life_lost'] (bool).

    Needed because the vector env's parent cannot call current_life(env), and info['life'] can be
    one step late on a death (see the module docstring). life_lost uses starter/train.py's rule.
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
    """Ends an episode as *truncated* the moment it enters the held-out stage (default 2-1).

    Why: with one_stage=False the game plays on past each flag, so a good agent would reach 2-1, the
    held-out evaluation level (CLAUDE.md: never tune on it). Truncation, not termination: the
    episode is cut, not lost, so the learner may still bootstrap (Omar's decision, PROJECT_LOG 03a).
    Sets info['held_out_guard'] = True on that step.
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
    """Build `num_envs` starter Mario games (HeldOutGuard(LifeInfo(make_env(...)))) that step together.

    Returns a SyncVectorEnv when num_envs == 1 (no worker process needed), otherwise an
    AsyncVectorEnv with one worker process per game. Both use SAME_STEP auto-reset.
    Observations: uint8 (num_envs, 4, 64, 84). Rewards, terminated, truncated: (num_envs,).

    The emulator has no randomness of its own (make_env uses no random no-op starts), so `seed`
    only seeds envs.action_space (random actions). Call envs.reset(seed=seed) for the first reset.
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
    """The correct next state s' for each env's transition, shape (num_envs, 4, 64, 84).

    With SAME_STEP auto-reset, obs[i] of an env that just finished is already the first observation
    of its next episode; the real last observation of the finished episode is infos['final_obs'][i].
    """
    next_obs = obs.copy()
    for i in np.flatnonzero(np.logical_or(terminated, truncated)):
        next_obs[i] = infos['final_obs'][i]
    return next_obs


def real_info(infos: dict, key: str, done: np.ndarray, default=0) -> np.ndarray:
    """info[key] of the step each env just took, shape (num_envs,); `default` where the key is absent.

    For an env that just finished, infos[key] already describes the reset of the next episode;
    the finished step's value is in infos['final_info'][key]. Gymnasium marks which envs carry a key
    with a boolean array infos['_' + key].
    """
    values = []
    for i, finished in enumerate(done):
        source = infos['final_info'] if finished else infos
        present = key in source and source['_' + key][i]
        values.append(source[key][i] if present else default)
    return np.array(values)

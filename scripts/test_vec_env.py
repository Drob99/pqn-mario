"""Correctness tests for src/vec_env.py (step01 a, b, c). Run: source scripts/env.sh && python scripts/test_vec_env.py

The emulator is deterministic, so a vector env and plain single starter envs that receive the same
actions must produce identical observations, rewards and flags. Most tests use that: the single
envs (stepped in this process, reset by hand) are the reference the vector env is checked against.
"""
from dataclasses import dataclass

import numpy as np
from gymnasium.vector import AsyncVectorEnv, AutoresetMode

from mario_env import current_life, make_env
from src.vec_env import LifeInfo, make_vec_env, real_info, real_next_obs


@dataclass
class TestConfig:
    life_steps: int = 600       # (a) random steps on one env
    lockstep_envs: int = 3      # (b, c) vector env size
    lockstep_steps: int = 1500  # (b, c) vector steps compared with the reference
    seed: int = 0


def test_lives(cfg: TestConfig) -> None:
    """(a) Does info['life'] track current_life(env)? And does LifeInfo's info['lives'] always?"""
    env = LifeInfo(make_env())
    rng = np.random.default_rng(cfg.seed)
    env.reset(seed=cfg.seed)
    late, lost, deaths_seen = 0, 0, 0
    for _ in range(cfg.life_steps):
        life_before = current_life(env)
        _, _, terminated, truncated, info = env.step(int(rng.integers(env.action_space.n)))
        life_after = current_life(env)
        late += int(info['life'] != life_after)
        assert info['lives'] == life_after
        expected_lost = life_after != life_before and (life_after == 255 or life_after < life_before)
        assert info['life_lost'] == expected_lost
        lost += int(info['life_lost'])
        deaths_seen += int(info['life_lost'] or terminated)
        if terminated or truncated:
            env.reset()
    env.close()
    assert lost > 0, 'no life was lost; increase life_steps'
    print(f"(a) lives: {cfg.life_steps} steps, {lost} lives lost; info['life'] != current_life on "
          f"{late} steps; info['lives'] == current_life on all steps: OK")


def test_default_autoreset_is_next_step(cfg: TestConfig) -> None:
    """(b) Gymnasium's default mode on our env: the step after an episode ends is a dummy reset step."""
    envs = AsyncVectorEnv([make_env] * 2, context='forkserver')
    assert envs.metadata['autoreset_mode'] == AutoresetMode.NEXT_STEP
    envs.reset(seed=cfg.seed)
    envs.action_space.seed(cfg.seed)
    for _ in range(1000):
        _, _, terminated, truncated, _ = envs.step(envs.action_space.sample())
        done = terminated | truncated
        if done.any():
            break
    obs, reward, terminated, _, _ = envs.step(envs.action_space.sample())
    i = int(np.flatnonzero(done)[0])
    envs.close()
    frames_equal = all(np.array_equal(obs[i, 0], obs[i, k]) for k in range(1, 4))
    assert reward[i] == 0 and not terminated[i] and frames_equal
    print(f"(b) default autoreset_mode = {AutoresetMode.NEXT_STEP.value}: the step after an episode end "
          f"ignores the action, returns reward 0 and the reset observation: confirmed")


def test_lockstep(cfg: TestConfig) -> None:
    """(a, b, c) SAME_STEP vector env vs. single reference envs, given the same actions."""
    n = cfg.lockstep_envs
    envs = make_vec_env(n, seed=cfg.seed)
    refs = [LifeInfo(make_env()) for _ in range(n)]
    obs, _ = envs.reset(seed=cfg.seed)
    ref_obs = np.stack([np.asarray(r.reset()[0]) for r in refs])
    assert obs.shape == (n, 4, 64, 84) and obs.dtype == np.uint8                       # (c)
    assert np.array_equal(obs, ref_obs)
    episodes_ended, lives_lost = 0, 0
    for _ in range(cfg.lockstep_steps):
        actions = envs.action_space.sample()
        obs_next, reward, terminated, truncated, infos = envs.step(actions)
        done = terminated | truncated
        s_next = real_next_obs(obs_next, terminated, truncated, infos)
        life_lost = real_info(infos, 'life_lost', done, default=False)
        for i, ref in enumerate(refs):
            r_obs, r_rew, r_term, r_trunc, r_info = ref.step(int(actions[i]))
            r_obs = np.asarray(r_obs)
            # (b) the stored transition's s' is the true last frame stack, never the next reset obs
            assert np.array_equal(s_next[i], r_obs)
            assert reward[i] == r_rew and terminated[i] == r_term and truncated[i] == r_trunc
            assert life_lost[i] == r_info['life_lost']                                  # (a)
            lives_lost += int(r_info['life_lost'])
            if r_term or r_trunc:
                episodes_ended += 1
                reset_obs = np.asarray(ref.reset()[0])
                assert np.array_equal(obs_next[i], reset_obs)  # (b) env i already started a new episode
                assert not np.array_equal(s_next[i], obs_next[i])
                # (c) frame stack restarted: all 4 frames are the new episode's first frame
                assert all(np.array_equal(obs_next[i, 0], obs_next[i, k]) for k in range(1, 4))
            else:
                # (c) stacking inside the worker: the oldest frame dropped, the others shifted by one
                assert np.array_equal(obs_next[i, :3], obs[i, 1:])
        obs = obs_next
    envs.close()
    for ref in refs:
        ref.close()
    assert episodes_ended >= 5, 'too few episode ends to test auto-reset'
    print(f"(b,c) SAME_STEP lockstep: {n} envs x {cfg.lockstep_steps} steps identical to single envs; "
          f"{episodes_ended} episode ends, {lives_lost} lives lost; s' at every episode end is the true "
          f"last obs (never the next episode's first); frames shift by one and restart at reset: OK")


if __name__ == '__main__':
    config = TestConfig()
    test_lives(config)
    test_default_autoreset_is_next_step(config)
    test_lockstep(config)
    print('VEC_ENV_TESTS_OK')

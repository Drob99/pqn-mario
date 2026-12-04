"""CPU checks of PQN: lambda-returns, networks, update, 2-1 guard, training loop.

A wrong lambda-return or LayerNorm switch still trains, just badly, so these tests compare against
hand-computed numbers.
Run: source scripts/env.sh && python scripts/test_pqn.py
"""
import csv
import math
import random
import statistics

import gymnasium as gym
import numpy as np
import torch

from ddqn import MarioQNet
from src.pqn import (PQNAgent, PQNConfig, epsilon, lambda_at_step, lambda_returns, load_checkpoint, rollout_lambda,
                     save_checkpoint, train_pqn, transition_flags)
from src.pqn_net import ChannelLayerNorm, build_pqn_net
from src.runinfo import REPO_ROOT
from src.vec_env import HeldOutGuard

STATE, ACTIONS = (4, 64, 84), 8


def col(*values: float) -> torch.Tensor:
    """A (T, 1) tensor: T steps of one env."""
    return torch.tensor(values, dtype=torch.float32).unsqueeze(1)


def test_lambda_hand_example() -> None:
    """gamma 0.9, lambda 0.8 (not 0.5, where lambda = 1 - lambda hides a swap), r = 1..4,
    max Q(s_{t+1}) = 10..40, s_2 terminal (done at t = 1):
    R3 = 4 + .9*40 = 40;  R2 = 3 + .9*(.8*40 + .2*30) = 37.2;  R1 = 2;  R0 = 1 + .9*(.8*2 + .2*10) = 4.24"""
    r, q, none = col(1, 2, 3, 4), col(10, 20, 30, 40), col(0, 0, 0, 0)
    got = lambda_returns(r, q, col(0, 1, 0, 0), none, 0.9, 0.8)
    assert torch.allclose(got, col(4.24, 2.0, 37.2, 40.0)), got
    # Truncation at t = 2 (2-1 guard), no terminal: R2 = 3 + .9*30 = 30, not chained into R3;
    # R1 = 2 + .9*(.8*30 + .2*20) = 27.2;  R0 = 1 + .9*(.8*27.2 + .2*10) = 22.384
    got = lambda_returns(r, q, none, col(0, 0, 1, 0), 0.9, 0.8)
    assert torch.allclose(got, col(22.384, 27.2, 30.0, 40.0)), got


def test_lambda_zero_is_one_step() -> None:
    """lambda = 0: R_t = r_t + gamma * (1 - terminal_t) * max Q(s_{t+1}) (one-step Q-learning)."""
    g = torch.Generator().manual_seed(0)
    r, q = torch.randn(32, 16, generator=g), torch.randn(32, 16, generator=g)
    term = torch.rand(32, 16, generator=g) < 0.1
    trunc = torch.rand(32, 16, generator=g) < 0.05
    got = lambda_returns(r, q, term, trunc, 0.99, 0.0)
    assert torch.allclose(got, r + 0.99 * (~term).float() * q)


def test_lambda_decay_grid() -> None:
    """All arms use the same Mario config and hit their intended schedule at absolute env steps."""
    from argparse import Namespace
    from dataclasses import asdict
    from scripts.train_pqn import CONFIGS, LAMBDA_DECAY_GRID, config_from_args

    steps = (0, 150_000, 300_000, 1_125_000, 2_250_000, 4_000_000, 4_250_000, 4_500_000, 5_000_000)
    expected = {
        'staged': (1, 0.825, 0.65, 0.65, 0.65, 0.65, 0.325, 0, 0),
        'linear': (1, 29 / 30, 14 / 15, 0.75, 0.5, 1 / 9, 1 / 18, 0, 0),
        'cosine': (1, 0.997261, 0.989074, 0.853553, 0.5, 0.030154, 0.007596, 0, 0),
    }
    assert [(run['name'], run['seed']) for run in LAMBDA_DECAY_GRID] == [
        (name, seed) for name in expected for seed in (0, 1, 2)]
    for i, run in enumerate(LAMBDA_DECAY_GRID):
        args = Namespace(grid='lambda_decay', array_index=i, total_env_steps=5_000_000, num_envs=16,
                         experiment='lambda_decay')
        cfg = config_from_args(args)
        baseline = PQNConfig(**CONFIGS['pqn_mario'], total_steps=cfg.total_steps, seed=cfg.seed,
                             experiment=cfg.experiment)
        assert all(value == getattr(baseline, key) for key, value in asdict(cfg).items()
                   if key not in ('lam', 'lam_schedule', 'lam_interpolation'))
        for step, value in zip(steps, expected[run['name']]):
            assert math.isclose(lambda_at_step(step, cfg), value, abs_tol=1e-6)
        args.total_env_steps = 1_000_000
        short = config_from_args(args)
        assert [lambda_at_step(step, short) for step in steps] == [lambda_at_step(step, cfg) for step in steps]


def test_lambda_hold_grid() -> None:
    from scripts.train_pqn import LAMBDA_HOLD_GRID

    names = ('linear', 'cosine', 'normal')
    assert [(run['name'], run['seed']) for run in LAMBDA_HOLD_GRID] == [
        (name, seed) for name in names for seed in (0, 1, 2)]
    linear, cosine, normal = [PQNConfig(**{k: v for k, v in LAMBDA_HOLD_GRID[i].items() if k != 'name'})
                              for i in (0, 3, 6)]
    steps = (0, 250_000, 500_000, 750_000, 1_000_000, 5_000_000)
    for cfg, expected in ((linear, (1, 0.9125, 0.825, 0.7375, 0.65, 0.65)),
                          (cosine, (1, 0.9487436867, 0.825, 0.7012563133, 0.65, 0.65))):
        rng = random.Random(0)
        assert all(math.isclose(rollout_lambda(step, cfg, rng), value) for step, value in zip(steps, expected))

    rng = random.Random(0)
    assert rollout_lambda(0, normal, rng) == 1.0
    early = [rollout_lambda(512, normal, rng) for _ in range(2048)]
    late = [rollout_lambda(1_000_000, normal, rng) for _ in early]
    assert all(0.30 <= value <= 1.0 for value in early + late)
    assert all(abs(statistics.mean(values) - 0.65) < 0.01 for values in (early, late))
    assert statistics.stdev(early) > 0.1 and 0.015 < statistics.stdev(late) < 0.025
    assert rollout_lambda(512, normal, random.Random(0)) == early[0]
    assert rollout_lambda(1_000_000, normal, random.Random(0)) == rollout_lambda(5_000_000, normal, random.Random(0))


def test_networks() -> None:
    """Shapes, LayerNorm placement, and: with LayerNorm off the net is the starter's online branch."""
    obs = torch.randint(0, 256, (5, *STATE), dtype=torch.uint8)
    prev = torch.randint(0, ACTIONS, (5,))
    on, off = build_pqn_net(STATE, ACTIONS, True), build_pqn_net(STATE, ACTIONS, False)
    assert on(obs, prev).shape == off(obs, prev).shape == (5, ACTIONS)
    assert sum(isinstance(m, (ChannelLayerNorm, torch.nn.LayerNorm)) for m in on.modules()) == 3 + 1 + 3
    starter = MarioQNet(STATE, ACTIONS).online
    off.load_state_dict(starter.state_dict())  # strict: same parameter names and shapes
    assert torch.equal(off(obs, prev), starter(obs, prev))
    x = ChannelLayerNorm(64)(torch.randn(2, 64, 3, 5) * 7 + 3)  # per pixel: mean 0, var 1 over channels
    assert torch.allclose(x.mean(1), torch.zeros(2, 3, 5), atol=1e-5)
    assert torch.allclose(x.var(1, unbiased=False), torch.ones(2, 3, 5), atol=1e-3)


def test_epsilon_and_update() -> None:
    cfg = PQNConfig(device='cpu', total_steps=1000)
    assert [round(epsilon(s, cfg), 4) for s in (0, 50, 100, 500)] == [1.0, 0.5005, 0.001, 0.001]
    absolute = PQNConfig(eps_finish=0.05, eps_decay_steps=300, total_steps=10_000, device='cpu')
    assert [round(epsilon(s, absolute), 4) for s in (0, 150, 300, 9_000)] == [1.0, 0.525, 0.05, 0.05]
    for use_ln in (True, False):
        cfg.use_layernorm, cfg.l2_final = use_ln, 1e-3
        agent = PQNAgent(STATE, ACTIONS, cfg)
        B = cfg.num_envs * cfg.num_steps
        obs = torch.randint(0, 256, (B, *STATE), dtype=torch.uint8)
        prev, act = torch.randint(0, ACTIONS, (B,)), torch.randint(0, ACTIONS, (B,))
        assert agent.select_actions(obs[:16], prev[:16], 0.5).shape == (16,)
        assert agent.max_q(obs[:16], prev[:16]).shape == (16,)
        before = [p.clone() for p in agent.net.parameters()]
        logs = agent.update(obs, prev, act, torch.randn(B))
        assert all(torch.isfinite(torch.tensor(v)) for v in logs.values()), logs
        assert all(not torch.equal(a, b) for a, b in zip(before, agent.net.parameters()))
        print(f'  update ok, use_layernorm={use_ln}:', {k: round(v, 4) for k, v in logs.items()})


class FakeStages(gym.Env):
    """Stands in for Mario: reports stage 1-4 for 2 steps, then 2-1 (the pretrained policy never clears 1-4)."""
    observation_space, action_space = gym.spaces.Discrete(1), gym.spaces.Discrete(1)

    def reset(self, **kwargs):
        self.t = 0
        return 0, {'world': 1, 'stage': 4}

    def step(self, action):
        self.t += 1
        return 0, 0.0, False, False, {'world': 1 if self.t < 3 else 2, 'stage': 4 if self.t < 3 else 1}


def test_guard_and_flags() -> None:
    env = HeldOutGuard(FakeStages())
    env.reset()
    flags = [env.step(0)[3] for _ in range(3)]
    assert flags == [False, False, True], flags
    # A guard truncation is bootstrapped; a lost life or a real termination stays terminal.
    terminal, truncation = transition_flags(np.array([False, False, True]), np.array([True, True, True]),
                                            np.array([False, True, False]))
    assert terminal.tolist() == [False, True, True] and truncation.tolist() == [True, False, False]


def test_short_runs_and_checkpoint() -> None:
    """Short runs with scheduled and fixed lambda: finite logs, correct lambda, checkpoint reloads."""
    for use_ln in (True, False):
        schedule = {'lam': 1.0, 'lam_schedule': ((512, 0.65), (1536, 0.0))} if use_ln else {}
        cfg = PQNConfig(device='cpu', num_envs=4, total_steps=2000, use_layernorm=use_ln, reward_scale=1 / 15,
                        experiment=f'test_pqn_ln{int(use_ln)}', checkpoint_every=10**9, **schedule)
        summary = train_pqn(cfg)
        run = REPO_ROOT / 'runs' / cfg.experiment / '0'
        updates = list(csv.DictReader(open(run / 'updates.csv')))
        episodes = list(csv.DictReader(open(run / 'episodes.csv')))
        assert summary['total_env_steps'] >= 2000 and len(updates) == math.ceil(2000 / (4 * 32))
        assert all(math.isfinite(float(u[k])) for u in updates for k in ('td_loss', 'grad_norm', 'q_abs_max'))
        assert float(updates[0]['q_abs_max_ratio']) == 1.0
        assert [float(u['lambda']) for u in updates] == [
            lambda_at_step(int(u['env_steps']) - cfg.num_envs * cfg.num_steps, cfg) for u in updates]
        agent = load_checkpoint(run / 'checkpoints' / 'final.pt')  # trained weights, then a save/load round trip
        save_checkpoint(agent, run / 'checkpoints' / 'roundtrip.pt')
        again = load_checkpoint(run / 'checkpoints' / 'roundtrip.pt')
        obs = torch.randint(0, 256, (6, *STATE), dtype=torch.uint8)
        prev = torch.randint(0, ACTIONS, (6,))
        assert torch.equal(agent.net(obs, prev), again.net(obs, prev))
        assert again.cfg.use_layernorm == use_ln and again.cfg.reward_scale == 1 / 15
        assert again.cfg.lam == cfg.lam and again.cfg.lam_schedule == cfg.lam_schedule
        last = updates[-1]
        print(f'  use_layernorm={use_ln}: {len(updates)} updates, {len(episodes)} episodes '
              f'({sorted({e["end"] for e in episodes})}), last td_loss {float(last["td_loss"]):.4f}, '
              f'|Q|max ratio {float(last["q_abs_max_ratio"]):.2f}, {summary["steps_per_s"]} steps/s')


def test_no_clipping_and_nonfinite_stop() -> None:
    """max_grad_norm=None gives the same update as an unreachable clip (1e12), unlike a tight one;
    a run with an absurd learning rate goes non-finite and stops cleanly, without a final.pt."""
    batch = [torch.randint(0, 256, (128, *STATE), dtype=torch.uint8), torch.randint(0, ACTIONS, (128,)),
             torch.randint(0, ACTIONS, (128,)), 100 * torch.randn(128)]
    params = {}
    for clip in (None, 1e12, 1e-3):
        torch.manual_seed(0)  # same initial weights and minibatch order for all three
        agent = PQNAgent(STATE, ACTIONS, PQNConfig(device='cpu', max_grad_norm=clip, num_epochs=1, num_minibatches=1))
        logs = agent.update(*batch)
        params[clip] = torch.cat([p.flatten() for p in agent.net.parameters()])
    assert torch.equal(params[None], params[1e12]) and not torch.equal(params[None], params[1e-3])
    assert logs['grad_norm'] > 1e-3  # the pre-clip norm is what is logged
    cfg = PQNConfig(device='cpu', num_envs=4, total_steps=4000, use_layernorm=False, max_grad_norm=None,
                    lr=1e6, experiment='test_pqn_nonfinite', checkpoint_every=10**9)
    summary = train_pqn(cfg)
    run = REPO_ROOT / 'runs' / cfg.experiment / '0'
    assert summary['stopped_nonfinite_at'] is not None and summary['total_env_steps'] < 4000, summary
    assert not (run / 'checkpoints' / 'final.pt').exists()
    print(f"  lr=1e6, no clipping: stopped at {summary['stopped_nonfinite_at']} env steps")


def test_short_normal_lambda() -> None:
    cfg = PQNConfig(device='cpu', num_envs=4, num_epochs=1, total_steps=512, lam=1.0,
                    lam_normal=(0.65, 0.25, 0.02, 256), experiment='test_pqn_normal_lambda')
    summary = train_pqn(cfg)
    run = REPO_ROOT / 'runs' / cfg.experiment / str(cfg.seed)
    assert summary['total_env_steps'] == 512 and summary['stopped_nonfinite_at'] is None
    with (run / 'updates.csv').open(newline='') as f:
        values = [float(row['lambda']) for row in csv.DictReader(f)]
    rng = random.Random(cfg.seed)
    assert values == [rollout_lambda(step, cfg, rng) for step in range(0, 512, 128)]
    assert load_checkpoint(run / 'checkpoints' / 'final.pt').cfg.lam_normal == cfg.lam_normal


def test_budget_independence() -> None:
    """A run cut at step b must equal a run of budget b, so 250k snapshots of one 5M run can stand
    in for shorter budgets. That holds if nothing in training reads the total budget: epsilon and the lr."""
    import train  # starter/train.py: the DDQN baseline's config
    from scripts.train_pqn import MARIO
    steps = (0, 150_000, 299_999, 300_000, 1_000_000, 4_900_000)
    short, long = (PQNConfig(**MARIO, total_steps=b, device='cpu') for b in (1_000_000, 5_000_000))
    assert [epsilon(s, short) for s in steps] == [epsilon(s, long) for s in steps]
    assert math.isclose(epsilon(300_000, long), 0.05) and epsilon(300_000, long) == epsilon(4_900_000, long)
    agent = PQNAgent(STATE, ACTIONS, short)  # no lr scheduler: the lr stays cfg.lr after updates
    B = short.num_envs * short.num_steps
    obs = torch.randint(0, 256, (B, *STATE), dtype=torch.uint8)
    for _ in range(2):
        agent.update(obs, torch.zeros(B, dtype=torch.long), torch.zeros(B, dtype=torch.long), torch.randn(B))
    assert [g['lr'] for g in agent.optimizer.param_groups] == [short.lr]
    # Starter DDQN: eps = max(0.05, 1.0 * 0.99999^step); no total-steps argument. Floor at ln 0.05 / ln 0.99999.
    cfg = train.CONFIG
    floor_step = math.ceil(math.log(cfg.eps_end) / math.log(cfg.eps_decay))
    ddqn_eps = lambda s: max(cfg.eps_end, 1.0 * cfg.eps_decay ** s)  # DDQNAgent.epsilon with eps_start = 1.0
    assert cfg.eps_decay == 0.99999 and ddqn_eps(floor_step) == cfg.eps_end < ddqn_eps(floor_step - 1)
    print(f'  PQN eps identical at budgets 1M/5M; lr fixed; DDQN eps floor 0.05 from step {floor_step:,}')



def test_variation_configs() -> None:
    """Each variation config differs from pqn_mario (the method) in exactly the one field it is about."""
    from dataclasses import asdict
    from scripts.train_pqn import (CAND5M_GRID, CONFIGS, LAMBDA_SWEEP_GRID, VAR_EPOCHS_GRID, VAR_LAMBDA_GRID,
                                   VAR_LNPLACE_GRID)
    strip = lambda run: {k: v for k, v in run.items() if k not in ('name', 'seed')}
    assert strip(CAND5M_GRID[0]) == CONFIGS['pqn_mario']   # pqn_mario is what the cand5m ln_on runs used
    assert strip(VAR_LAMBDA_GRID[0]) == CONFIGS['pqn_lambda0']  # ... and lam0 what the var_lambda lam0 runs used
    base = asdict(PQNConfig(**CONFIGS['pqn_mario']))
    expected = {'pqn_lambda0': ('lam', 0.0), 'pqn_lambda035': ('lam', 0.35), 'pqn_lambda050': ('lam', 0.5),
                'pqn_lambda090': ('lam', 0.9), 'pqn_lambda100': ('lam', 1.0),
                'pqn_epochs2': ('num_epochs', 2), 'pqn_epochs4': ('num_epochs', 4),
                'pqn_ln_dense': ('placement', 'dense'), 'pqn_ln_conv': ('placement', 'conv')}
    assert set(CONFIGS) == {'pqn_mario', *expected}
    for name, (field, value) in expected.items():
        cfg = asdict(PQNConfig(**CONFIGS[name]))
        assert [k for k in base if cfg[k] != base[k]] == [field] and cfg[field] == value, name
    assert [(r['name'], r['seed']) for r in LAMBDA_SWEEP_GRID] == [
        (n, s) for n in ('lam100', 'lam090', 'lam035', 'lam050') for s in (0, 1, 2)]  # §i priority order
    assert [(r['name'], r['seed']) for r in VAR_EPOCHS_GRID] == [(n, s) for n in ('e2', 'e4') for s in (0, 1, 2)]
    assert [(r['name'], r['seed']) for r in VAR_LNPLACE_GRID] == [
        (n, s) for n in ('ln_dense', 'ln_conv') for s in (0, 1, 2)]
    print(f'  {len(expected)} variation configs: one field each vs pqn_mario; grids in §i order')


if __name__ == '__main__':
    for test in (test_lambda_hand_example, test_lambda_zero_is_one_step, test_lambda_decay_grid, test_lambda_hold_grid,
                 test_networks, test_epsilon_and_update,
                 test_guard_and_flags, test_short_runs_and_checkpoint, test_short_normal_lambda,
                 test_no_clipping_and_nonfinite_stop, test_budget_independence, test_variation_configs):
        test()
        print('passed', test.__name__)
    print('PQN_TESTS_OK')

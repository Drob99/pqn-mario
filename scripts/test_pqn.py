"""CPU checks of the PQN learner (step 03a-1): lambda-returns, network shapes, one update.

Why: the lambda-return recursion and the LayerNorm switch are easy to get subtly wrong, and a wrong
target still trains, just badly. These tests compare against numbers computed by hand.
Run: source scripts/env.sh && python scripts/test_pqn.py
"""
import torch

from ddqn import MarioQNet
from src.pqn import PQNAgent, PQNConfig, epsilon, lambda_returns
from src.pqn_net import ChannelLayerNorm, build_pqn_net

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


if __name__ == '__main__':
    for test in (test_lambda_hand_example, test_lambda_zero_is_one_step, test_networks, test_epsilon_and_update):
        test()
        print('passed', test.__name__)
    print('PQN_TESTS_OK')

"""CPU tests for the fixed-batch activation-norm diagnostic."""
import csv
from pathlib import Path
import tempfile

import numpy as np
import torch

from scripts.activation_norms import _mean_l2, main, measure_network
from src.pqn import PQNAgent, PQNConfig, save_checkpoint


STATE, ACTIONS = (4, 64, 84), 8
EXPERIMENTS = {
    'all': 'cand5m_pqn/ln_on',
    'none': 'cand5m_pqn/ln_off',
    'dense': 'var_lnplace/ln_dense',
    'conv': 'var_lnplace/ln_conv',
}


def make_agent(placement: str, seed: int = 0) -> PQNAgent:
    cfg = PQNConfig(device='cpu', placement=placement, experiment=EXPERIMENTS[placement], seed=seed)
    return PQNAgent(STATE, ACTIONS, cfg)


def test_norm_axes() -> None:
    conv = torch.ones(2, 3, 4, 5)  # L2 over 3 channels at every pixel.
    dense = torch.ones(2, 7)       # L2 over 7 hidden features per item.
    assert torch.isclose(torch.tensor(_mean_l2(conv)), torch.tensor(3 ** 0.5))
    assert torch.isclose(torch.tensor(_mean_l2(dense)), torch.tensor(7 ** 0.5))


def test_hooks_do_not_change_output() -> None:
    obs = torch.randint(0, 256, (3, *STATE), dtype=torch.uint8)
    prev = torch.tensor([0, 1, 2])
    for placement in EXPERIMENTS:
        torch.manual_seed(7)
        agent = make_agent(placement)
        agent.net.eval()
        with torch.no_grad():
            plain = agent.net(obs, prev)
        norms, hooked = measure_network(agent.net, obs, prev)
        with torch.no_grad():
            after = agent.net(obs, prev)
        assert torch.equal(plain, hooked) and torch.equal(plain, after)
        assert list(norms) == ['conv1', 'conv2', 'conv3', 'dense']
        assert all(np.isfinite(value) and value >= 0 for value in norms.values())


def test_script_all_placements() -> None:
    rng = np.random.default_rng(11)
    obs = rng.integers(0, 256, (5, *STATE), dtype=np.uint8)
    prev = rng.integers(0, ACTIONS, 5, dtype=np.int64)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        batch, out = root / 'obs.npz', root / 'activation_norms.csv'
        np.savez(batch, obs=obs, prev_actions=prev)
        checkpoints = []
        for seed, placement in enumerate(EXPERIMENTS):
            path = root / f'{placement}.pt'
            save_checkpoint(make_agent(placement, seed), path)
            checkpoints.append(path)
        main(['--checkpoints', *map(str, checkpoints), '--obs', str(batch), '--out', str(out)])
        with out.open(newline='') as f:
            rows = list(csv.DictReader(f))
    assert len(rows) == 16
    assert {row['condition'] for row in rows} == {'pqn', 'pqn_noln', 'pqn_ln_dense', 'pqn_ln_conv'}
    assert {row['layer'] for row in rows} == {'conv1', 'conv2', 'conv3', 'dense'}
    assert {row['placement'] for row in rows} == set(EXPERIMENTS)
    assert all(float(row['mean_l2_norm']) >= 0 and np.isfinite(float(row['max_abs_q'])) for row in rows)


if __name__ == '__main__':
    test_norm_axes()
    test_hooks_do_not_change_output()
    test_script_all_placements()
    print('ACTIVATION_NORMS_TESTS_OK')

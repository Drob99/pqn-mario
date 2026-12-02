"""submission/agent.py loads every final checkpoint into exactly the network it was trained with (step 12a).

Why: the held-out evaluation and verify.py both go through submission/agent.py. Before step 12a it built the
network from 'use_layernorm' alone, so an LN-placement checkpoint (ln_dense, ln_conv) got the wrong net. Here,
for every PQN condition with a final.pt (all seeds), the agent's network must (1) load the state_dict strictly
and (2) give the same Q on a fixed batch of 8 observations as the training code's own loader
(src/pqn.py load_checkpoint). The DDQN baseline is checked against the starter's loader. A checkpoint whose
saved placement is wrong must fail to load. CPU only; reads Omar's checkpoints on Ibex.
Run: source scripts/env.sh && python tests/test_submission_agent.py
"""
import tempfile
from pathlib import Path

import numpy as np
import torch

from agent import load_agent  # starter/agent.py (PYTHONPATH=starter:.)
from scripts.eval_heldout import load_submission_policy
from scripts.make_figures import PATHS
from src.pqn import load_checkpoint

RUNS = Path('/ibex/user/abdaob0b/cs224-mario/runs')  # checkpoints are not in git
PQN_CONDITIONS = ('pqn', 'pqn_noln', 'pqn_ln_dense', 'pqn_ln_conv', 'pqn_lambda0', 'pqn_lambda035', 'pqn_lambda050',
                  'pqn_lambda090', 'pqn_lambda100', 'pqn_epochs2', 'pqn_epochs4')
SEEDS, TOL = (0, 1, 2), 1e-6


def fixed_batch() -> tuple[torch.Tensor, torch.Tensor]:
    """8 uint8 (4, 64, 84) observations and previous actions, the same every run."""
    rng = np.random.default_rng(0)
    obs = torch.as_tensor(rng.integers(0, 256, size=(8, 4, 64, 84), dtype=np.uint8))
    return obs, torch.as_tensor(rng.integers(0, 8, size=8))


def final(cond: str, seed: int) -> Path:
    path = RUNS / PATHS[cond] / str(seed) / 'checkpoints' / 'final.pt'
    assert path.exists(), f'missing {path}'
    return path


@torch.no_grad()
def max_q_diff(net_a: torch.nn.Module, net_b: torch.nn.Module) -> float:
    obs, prev = fixed_batch()
    return float((net_a.eval()(obs, prev) - net_b.eval()(obs, prev)).abs().max())


def test_pqn_checkpoints() -> None:
    for cond in PQN_CONDITIONS:
        diffs = []
        for s in SEEDS:
            ours, train = load_submission_policy(final(cond, s)).net, load_checkpoint(final(cond, s)).net
            assert list(ours.state_dict()) == list(train.state_dict()), (cond, s)  # same layers, same names
            diffs.append(max_q_diff(ours, train))
        assert max(diffs) < TOL, (cond, diffs)
        print(f'  {cond:14s} seeds 0-2: strict load OK, max |dQ| = {max(diffs):.1e}')
    print('passed test_pqn_checkpoints')


def test_ddqn_checkpoints() -> None:
    for s in SEEDS:
        ours = load_submission_policy(final('ddqn', s)).net
        starter, _ = load_agent(final('ddqn', s))
        d = max_q_diff(ours, starter.net.online)
        assert d < TOL, (s, d)
    print('passed test_ddqn_checkpoints (vs starter load_agent)')


def test_wrong_placement_fails() -> None:
    """ln_conv weights with the saved placement changed to 'dense' must not load."""
    saved = torch.load(final('pqn_ln_conv', 0), map_location='cpu', weights_only=True)
    saved['agent_cfg'] = dict(saved['agent_cfg'], placement='dense')
    with tempfile.TemporaryDirectory() as tmp:
        torch.save(saved, Path(tmp) / 'wrong.pt')
        try:
            load_submission_policy(Path(tmp) / 'wrong.pt')
        except RuntimeError as err:  # strict load_state_dict: missing / unexpected keys
            print('  wrong placement rejected:', str(err).splitlines()[0])
        else:
            raise AssertionError('a checkpoint with the wrong placement loaded')
    print('passed test_wrong_placement_fails')


if __name__ == '__main__':
    test_pqn_checkpoints()
    test_ddqn_checkpoints()
    test_wrong_placement_fails()
    print('SUBMISSION_AGENT_TESTS_OK')

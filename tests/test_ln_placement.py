"""CPU tests for the PQN LayerNorm placement switch."""
import json
from dataclasses import asdict
from pathlib import Path
import tempfile

import torch

from src.pqn import PQNAgent, PQNConfig, load_checkpoint
from src.pqn_net import ChannelLayerNorm, build_pqn_net, resolve_placement
from scripts.train_pqn import CONFIGS


STATE, ACTIONS = (4, 64, 84), 8
FIXTURES = Path(__file__).parent / 'fixtures'


def test_placements_and_forward() -> None:
    obs = torch.randint(0, 256, (4, *STATE), dtype=torch.uint8)
    prev = torch.randint(0, ACTIONS, (4,))
    expected_positions = {
        'all': (['1', '4', '7'], ['1']),
        'none': ([], []),
        'dense': ([], ['1']),
        'conv': (['1', '4', '7'], []),
    }
    for placement in ('all', 'none', 'dense', 'conv'):
        net = build_pqn_net(STATE, ACTIONS, True, placement)
        conv_lns = [name for name, module in net.cnn.named_modules()
                    if isinstance(module, ChannelLayerNorm)]
        dense_lns = [name for name, module in net.head.named_modules()
                     if isinstance(module, torch.nn.LayerNorm)]
        assert (conv_lns, dense_lns) == expected_positions[placement]
        assert net(obs, prev).shape == (4, ACTIONS)

    assert resolve_placement(True, None) == 'all'
    assert resolve_placement(False, None) == 'none'
    assert resolve_placement(False, 'dense') == 'dense'
    try:
        resolve_placement(True, 'bad')
    except ValueError:
        pass
    else:
        raise AssertionError('invalid placement did not raise')


def test_all_none_fixtures_and_strict_load() -> None:
    for placement in ('all', 'none'):
        net = build_pqn_net(STATE, ACTIONS, True, placement)
        expected = json.loads((FIXTURES / f'pqn_net_keys_{placement}.json').read_text())
        actual = [[key, list(value.shape)] for key, value in net.state_dict().items()]
        assert actual == expected
    all_net = build_pqn_net(STATE, ACTIONS, True, 'all')
    clone = build_pqn_net(STATE, ACTIONS, True, 'all')
    clone.load_state_dict(all_net.state_dict(), strict=True)


def test_configs_and_old_saved_config() -> None:
    base = asdict(PQNConfig(**CONFIGS['pqn_mario']))
    for name, placement in (('pqn_ln_dense', 'dense'), ('pqn_ln_conv', 'conv')):
        cfg = asdict(PQNConfig(**CONFIGS[name]))
        changed = [key for key in base if cfg[key] != base[key]]
        assert changed == ['placement'] and cfg['placement'] == placement
    for use_layernorm, expected_placement in ((True, 'all'), (False, 'none')):
        old_cfg = dict(base, use_layernorm=use_layernorm)
        old_cfg.pop('placement')
        loaded = PQNConfig(**old_cfg)
        assert loaded.placement is None
        assert resolve_placement(loaded.use_layernorm, loaded.placement) == expected_placement

        old_agent = PQNAgent(STATE, ACTIONS, loaded)
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / 'old.pt'
            torch.save({
                'state_dim': STATE,
                'action_dim': ACTIONS,
                'agent_cfg': old_cfg,
                'online_state_dict': old_agent.net.state_dict(),
            }, checkpoint)
            reloaded = load_checkpoint(checkpoint)
        assert reloaded.cfg.placement is None
        assert reloaded.cfg.use_layernorm is use_layernorm

    agent = PQNAgent(STATE, ACTIONS, PQNConfig(device='cpu', placement='dense'))
    assert len([m for m in agent.net.cnn.modules() if isinstance(m, ChannelLayerNorm)]) == 0
    assert len([m for m in agent.net.head.modules() if isinstance(m, torch.nn.LayerNorm)]) == 1


if __name__ == '__main__':
    test_placements_and_forward()
    test_all_none_fixtures_and_strict_load()
    test_configs_and_old_saved_config()
    print('LN_PLACEMENT_TESTS_OK')

"""Step 11c (preregistration §k): ddqn_g099 must differ from the official baseline cand5m_ddqn in gamma only.

Why: the supplementary run isolates the discount; any other difference would make it a different baseline.
Run: source scripts/env.sh && python tests/test_ddqn_gamma.py
"""
import dataclasses
import json
import tempfile
from pathlib import Path

from scripts.ddqn_ref import configure_starter
from src.runinfo import REPO_ROOT


def test_gamma_is_the_only_difference() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        official, _ = configure_starter(5_000_000, 0, Path(tmp))
        g099, _ = configure_starter(5_000_000, 0, Path(tmp), gamma=0.99)
    official, g099 = dataclasses.asdict(official), dataclasses.asdict(g099)
    assert [k for k in official if official[k] != g099[k]] == ['gamma'], (official, g099)
    assert official['gamma'] == 0.9 and g099['gamma'] == 0.99
    # gamma=None must still give exactly the config the official runs recorded (device aside: CPU here)
    recorded = json.load(open(REPO_ROOT / 'runs' / 'cand5m_ddqn' / '0' / 'summary.json'))['config']
    assert {k: v for k, v in official.items() if k != 'device'} == {k: v for k, v in recorded.items() if k != 'device'}
    print('  ddqn_g099 vs cand5m_ddqn: only gamma differs (0.9 -> 0.99); gamma=None == recorded cand5m_ddqn config')


if __name__ == '__main__':
    test_gamma_is_the_only_difference()
    print('DDQN_GAMMA_TESTS_OK')

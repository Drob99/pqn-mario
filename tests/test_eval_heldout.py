"""CPU tests for the held-out harness (muhammet-02).

Blind rule: on stage 2-1 only an untrained network is used. Trained checkpoints are tested on 1-1.

  source scripts/env.sh && python tests/test_eval_heldout.py
"""
from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import numpy as np
import torch

from mario_env import COURSE_MOVEMENT, make_env, run_game
from scripts.eval_heldout import (N_NOOPS, NoopStartPolicy, ROW_FIELDS, assert_noop_index,
                                  evaluate, load_submission_policy, noop_count, write_csv)
from src.pqn_net import build_pqn_net
from src.runinfo import REPO_ROOT

OMAR = Path('/ibex/user/abdaob0b/cs224-mario/runs')
PQN_FINAL = OMAR / 'cand5m_pqn/ln_on/0/checkpoints/final.pt'


class RecordingPolicy:
    """Records actions; returns a fixed action after optional scripted prefix."""

    def __init__(self, actions, scripted=None, fill: int = 1):
        self.actions = actions
        self.scripted = list(scripted or [])
        self.fill = fill
        self.seen = []
        self.prev_action = 0

    def reset(self):
        self.seen = []
        self.prev_action = 0
        self._i = 0

    def act(self, obs):
        if self._i < len(self.scripted):
            a = self.scripted[self._i]
        else:
            a = self.fill
        self._i += 1
        self.seen.append(a)
        self.prev_action = a
        return a


class UntrainedGreedy:
    def __init__(self):
        self.net = build_pqn_net((4, 64, 84), len(COURSE_MOVEMENT), use_layernorm=True)
        self.net.eval()
        self.actions = [list(a) for a in COURSE_MOVEMENT]
        self.prev_action = 0

    def reset(self):
        self.prev_action = 0

    @torch.no_grad()
    def act(self, obs):
        q = self.net(torch.as_tensor(np.asarray(obs)).unsqueeze(0),
                     torch.tensor([self.prev_action]))
        self.prev_action = int(q.argmax(dim=1).item())
        return self.prev_action


def test_noop_emits_exactly_n_then_delegates():
    actions = [list(a) for a in COURSE_MOVEMENT]
    inner = RecordingPolicy(actions, fill=3)
    n = 5
    wrapped = NoopStartPolicy(inner, n, noop_index=0)
    wrapped.reset()
    obs = np.zeros((4, 64, 84), np.uint8)
    got = [wrapped.act(obs) for _ in range(n + 3)]
    assert got[:n] == [0] * n, got
    assert got[n:] == [3, 3, 3], got
    assert inner.seen == [3, 3, 3], inner.seen
    print('test_noop_emits_exactly_n_then_delegates OK')


def test_episode0_matches_direct_run_game_on_1_1():
    assert PQN_FINAL.exists(), f'missing Omar checkpoint {PQN_FINAL}'
    policy = load_submission_policy(PQN_FINAL, device='cpu')
    assert_noop_index(policy)
    actions = policy.actions
    env = make_env(start='1-1', one_stage=True, shaped=False, actions=actions)
    try:
        direct = run_game(env, policy, actions)
        wrapped = NoopStartPolicy(policy, 0, noop_index=0)
        via = run_game(env, wrapped, actions)
    finally:
        env.close()
    assert via['max_x'] == direct['max_x'], (via, direct)
    assert via['steps'] == direct['steps'], (via, direct)
    assert via['stages_cleared'] == direct['stages_cleared'], (via, direct)
    print('test_episode0_matches_direct_run_game_on_1_1 OK',
          f"max_x={direct['max_x']} steps={direct['steps']}")


def test_csv_schema():
    row = {k: 0 for k in ROW_FIELDS}
    row.update({'condition': 'pqn', 'seed': 0, 'checkpoint': 'x.pt', 'wall_s': 0.1})
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / 't.csv'
        write_csv(path, [row])
        with open(path, newline='') as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames == ROW_FIELDS, reader.fieldnames
            got = next(reader)
        assert list(got.keys()) == ROW_FIELDS
    print('test_csv_schema OK')


def test_2_1_env_with_untrained_network():
    """Blind rule: trained checkpoints are never run on 2-1 here."""
    policy = UntrainedGreedy()
    assert_noop_index(policy)
    env = make_env(start='2-1', one_stage=True, shaped=False, actions=policy.actions)
    try:
        obs, info = env.reset()
        assert (info['world'], info['stage']) == (2, 1), info
        policy.reset()
        for _ in range(5):
            obs, reward, terminated, truncated, info = env.step(policy.act(np.asarray(obs)))
            if terminated or truncated:
                break
        assert obs.shape == (4, 64, 84)
    finally:
        env.close()
    print('test_2_1_env_with_untrained_network OK')


def test_noop_table_matches_preregistration():
    assert N_NOOPS == [0, 28, 19, 9, 22, 13, 16, 2, 11, 22], N_NOOPS
    assert [noop_count(i) for i in range(10)] == N_NOOPS
    print('test_noop_table_matches_preregistration OK')


def main() -> None:
    test_noop_table_matches_preregistration()
    test_noop_emits_exactly_n_then_delegates()
    test_csv_schema()
    test_2_1_env_with_untrained_network()
    test_episode0_matches_direct_run_game_on_1_1()
    print('EVAL_HELDOUT_TESTS_OK')


if __name__ == '__main__':
    main()

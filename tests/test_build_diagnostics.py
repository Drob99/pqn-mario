"""Checks of scripts/build_diagnostics.py on hand-made inputs (step 12b).

Why: diagnostics.csv and run_hardware.csv feed §5, §6 and Table 3, so each metric is checked against a value
computed by hand: the last-500k window, the raw-unit TD loss, the non-finite count, the GPU parse, the
checkpoint rows (one per layer plus q_abs_max), and that the fixed batch is the same every time and stays in
the training levels.
Run: source scripts/env.sh && python tests/test_build_diagnostics.py
"""
import csv
import tempfile
from pathlib import Path

import torch

from scripts.build_diagnostics import (BATCH_SIZE, batch_sha256, build_batch, ckpt_rows, hardware_row, parse_gpu,
                                       train_log_rows)
from src.pqn import PQNAgent, PQNConfig, save_checkpoint

UPDATE_FIELDS = ['env_steps', 'td_loss', 'grad_norm', 'q_abs_mean', 'q_abs_max', 'q_abs_max_ratio',
                 'q_abs_max_raw', 'q_bound_raw', 'epsilon', 'steps_per_s']


def write_updates(path: Path, rows: list[tuple]) -> None:
    """rows: (env_steps, td_loss, grad_norm, q_abs_max_raw); other columns are filler."""
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=UPDATE_FIELDS)
        w.writeheader()
        for steps, td, g, q in rows:
            w.writerow({'env_steps': steps, 'td_loss': td, 'grad_norm': g, 'q_abs_mean': 1, 'q_abs_max': 1,
                        'q_abs_max_ratio': 1, 'q_abs_max_raw': q, 'q_bound_raw': 1200, 'epsilon': 0.05,
                        'steps_per_s': 1000})


def test_train_log_rows() -> None:
    # end = 1,000,000: the last-500k window is env_steps > 500,000 (rows 3-5); row 2 sits exactly on the edge.
    rows = [(100_000, 9.0, 99.0, 50.0), (500_000, 9.0, 99.0, 70.0), (600_000, 0.01, 1.0, 60.0),
            (800_000, 0.03, 3.0, float('nan')), (1_000_000, 0.02, 2.0, 40.0)]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'updates.csv'
        write_updates(path, rows)
        got = {r['metric']: r['value'] for r in train_log_rows('pqn', 0, path, reward_scale=0.1)}
    assert got['q_abs_max'] == 70.0, got                                    # whole run, NaN ignored
    assert got['grad_norm_median_last500k'] == 2.0, got                     # median of 1, 3, 2
    assert abs(got['td_loss_median_last500k'] - 0.02 / 0.1 ** 2) < 1e-12, got  # median 0.02, raw = / scale^2
    assert got['nonfinite_updates'] == 1, got
    print('passed test_train_log_rows')


def test_parse_gpu_and_hardware_row() -> None:
    assert parse_gpu('billing=12,cpu=12,gres/gpu:v100=1,gres/gpu=1,mem=64G,node=1\n') == 'v100'
    assert parse_gpu('cpu=4,gres/gpu:a100=1,gres/gpu=1') == 'a100'
    try:
        parse_gpu('cpu=8,mem=32G')
    except AssertionError:
        pass
    else:
        raise AssertionError('a job without a GPU type was accepted')
    summary = {'host': 'gpu210-14', 'total_env_steps': 5_000_192, 'wall_clock_s': 5019.2, 'steps_per_s': 996.2}
    assert hardware_row('pqn', 0, summary, 'v100') == {'condition': 'pqn', 'seed': 0, 'host': 'gpu210-14',
        'gpu': 'v100', 'env_steps': 5_000_192, 'wall_s': 5019.2, 'env_steps_per_s': 996.2}
    print('passed test_parse_gpu_and_hardware_row')


def test_ckpt_rows() -> None:
    cfg = PQNConfig(device='cpu', experiment='cand5m_pqn/ln_on', seed=1, reward_scale=1 / 15)
    agent = PQNAgent((4, 64, 84), 8, cfg)
    obs = torch.randint(0, 256, (4, 4, 64, 84), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    prev = torch.tensor([0, 1, 2, 3])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'final.pt'
        save_checkpoint(agent, path)
        rows = ckpt_rows('pqn', 1, path, obs, prev)
    assert [(r['metric'], r['layer']) for r in rows] == [('act_norm_mean', 'conv1'), ('act_norm_mean', 'conv2'),
        ('act_norm_mean', 'conv3'), ('act_norm_mean', 'dense'), ('q_abs_max', '')], rows
    with torch.no_grad():
        q = agent.net(obs, prev).abs().max().item()
    assert abs(rows[-1]['value'] - q * 15) < 1e-6 * q * 15, (rows[-1], q)  # raw units: / reward_scale
    assert all(r['source'] == 'final_ckpt' for r in rows)
    print('passed test_ckpt_rows')


def test_batch_fixed_and_on_training_levels() -> None:
    obs, prev = build_batch()   # asserts internally that every frame is in its level (1-1 or 1-2)
    obs2, prev2 = build_batch()
    assert obs.shape == (BATCH_SIZE, 4, 64, 84) and obs.dtype == torch.uint8 and prev.shape == (BATCH_SIZE,)
    assert batch_sha256(obs, prev) == batch_sha256(obs2, prev2)
    print(f'passed test_batch_fixed_and_on_training_levels (sha256 {batch_sha256(obs, prev)[:12]})')


if __name__ == '__main__':
    for test in (test_train_log_rows, test_parse_gpu_and_hardware_row, test_ckpt_rows,
                 test_batch_fixed_and_on_training_levels):
        test()
    print('BUILD_DIAGNOSTICS_TESTS_OK')

"""Run-level data products that need only finished runs (step 12b): diagnostics.csv and run_hardware.csv.

Why: §5 (ablation) and §6 (claims vs. reality) quote training diagnostics (Q-value size, gradient norms, TD loss,
non-finite updates) and pre-LayerNorm activation norms, and Table 3 row 1 quotes the PQN / DDQN speed ratio.
Those numbers must come from one script and one CSV each, not from ad-hoc commands.

- results/analysis/diagnostics.csv, long format (condition, seed, source, metric, layer, value):
  * source train_log (PQN conditions; DDQN has no updates.csv): q_abs_max (raw reward units, whole run),
    grad_norm_median_last500k (pre-clip), td_loss_median_last500k (raw units: logged loss / reward_scale^2),
    nonfinite_updates (update rows with a non-finite logged value).
  * source final_ckpt (pqn, pqn_noln, pqn_ln_dense, pqn_ln_conv, ddqn, ddqn_g099): act_norm_mean per layer (conv1..3, dense;
    the output of each layer before any LayerNorm, Selim's scripts/activation_norms.measure_network) and
    q_abs_max on the batch in raw reward units (PQN nets predict reward x reward_scale, so / reward_scale;
    DDQN is unscaled), from final.pt on ONE fixed batch (build_batch).
- results/run_hardware.csv: condition, seed, host, gpu, env_steps, wall_s, env_steps_per_s per official run, from
  summary.json; the GPU type from sacct (summary.json does not record it).

The fixed batch: 256 observations of a uniformly random policy (actions from np.random.default_rng(0)), 128 on 1-1
and 128 on 1-2 (training levels; one_stage=True so an episode never leaves its level; never 2-1), every 8th frame
kept. prev_action is the action that produced the frame, as the network sees it in training.

Run (Ibex, CPU): source scripts/env.sh && python scripts/build_diagnostics.py [--skip-hardware]
"""
import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np
import torch

from agent import load_agent                  # starter/agent.py
from mario_env import make_env
from scripts.activation_norms import checkpoint_rows, measure_network
from scripts.make_figures import PATHS
from src.runinfo import REPO_ROOT

RUNS = Path('/ibex/user/abdaob0b/cs224-mario/runs')  # logs and checkpoints are not in git
SEEDS, LAST = (0, 1, 2), 500_000
PQN_CONDITIONS = [c for c in PATHS if not c.startswith('ddqn')]
ACT_CONDITIONS = ('pqn', 'pqn_noln', 'pqn_ln_dense', 'pqn_ln_conv', 'ddqn', 'ddqn_g099')
HARDWARE_CONDITIONS = list(PATHS)  # every official run, ddqn_g099 included (step 12d)
BATCH_SIZE, BATCH_LEVELS, BATCH_SEED, BATCH_EVERY = 256, ('1-1', '1-2'), 0, 8
DIAG_FIELDS = ['condition', 'seed', 'source', 'metric', 'layer', 'value']
HW_FIELDS = ['condition', 'seed', 'host', 'gpu', 'env_steps', 'wall_s', 'env_steps_per_s']


def train_log_rows(cond: str, seed: int, updates: Path, reward_scale: float) -> list[dict]:
    """The four train_log metrics from one run's updates.csv."""
    with updates.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    numeric = [{k: float(v) for k, v in r.items() if v != ''} for r in rows]
    end = max(r['env_steps'] for r in numeric)
    last = [r for r in numeric if r['env_steps'] > end - LAST]
    values = {'q_abs_max': max(r['q_abs_max_raw'] for r in numeric if math.isfinite(r['q_abs_max_raw'])),
              'grad_norm_median_last500k': float(np.median([r['grad_norm'] for r in last])),
              'td_loss_median_last500k': float(np.median([r['td_loss'] for r in last])) / reward_scale ** 2,
              'nonfinite_updates': sum(not all(math.isfinite(v) for v in r.values()) for r in numeric)}
    return [{'condition': cond, 'seed': seed, 'source': 'train_log', 'metric': m, 'layer': '', 'value': v}
            for m, v in values.items()]


def build_batch() -> tuple[torch.Tensor, torch.Tensor]:
    """The fixed observation batch (see the module docstring): uint8 (256, 4, 64, 84) and long (256,)."""
    rng = np.random.default_rng(BATCH_SEED)
    obs_list, prev_list = [], []
    for level in BATCH_LEVELS:
        env = make_env(start=level, one_stage=True)
        n_actions = env.action_space.n
        env.reset()
        kept, t = 0, 0
        while kept < BATCH_SIZE // len(BATCH_LEVELS):
            action = int(rng.integers(n_actions))
            obs, _, terminated, truncated, info = env.step(action)
            assert f"{info['world']}-{info['stage']}" == level, f'left {level}: {info}'  # training levels only
            t += 1
            if t % BATCH_EVERY == 0:
                obs_list.append(np.asarray(obs, dtype=np.uint8))
                prev_list.append(action)
                kept += 1
            if terminated or truncated:
                env.reset()
        env.close()
    return torch.from_numpy(np.stack(obs_list)), torch.tensor(prev_list, dtype=torch.long)


def batch_sha256(obs: torch.Tensor, prev: torch.Tensor) -> str:
    return hashlib.sha256(obs.numpy().tobytes() + prev.numpy().tobytes()).hexdigest()


def ckpt_rows(cond: str, seed: int, final: Path, obs: torch.Tensor, prev: torch.Tensor) -> list[dict]:
    """act_norm_mean per layer and q_abs_max on the batch for one final.pt (PQN or starter DDQN)."""
    if cond.startswith('ddqn'):
        agent, _ = load_agent(final)
        net = agent.net.online.eval()
        norms, q = measure_network(net, obs, prev)
        measured = [{'layer': k, 'mean_l2_norm': v, 'max_abs_q': q.abs().max().item()} for k, v in norms.items()]
        scale = 1.0  # the starter DDQN trains on the unscaled course reward
    else:
        measured = checkpoint_rows(final, obs, prev)
        assert {(r['condition'], r['seed']) for r in measured} == {(cond, seed)}, (final, measured[0])
        scale = float(torch.load(final, map_location='cpu', weights_only=True)['reward_scale'])
    out = [{'condition': cond, 'seed': seed, 'source': 'final_ckpt', 'metric': 'act_norm_mean', 'layer': r['layer'],
            'value': r['mean_l2_norm']} for r in measured]
    return out + [{'condition': cond, 'seed': seed, 'source': 'final_ckpt', 'metric': 'q_abs_max', 'layer': '',
                   'value': measured[0]['max_abs_q'] / scale}]


def build_diagnostics(runs: Path = RUNS) -> list[dict]:
    rows = []
    for cond in PQN_CONDITIONS:
        for seed in SEEDS:
            run = runs / PATHS[cond] / str(seed)
            scale = json.loads((run / 'summary.json').read_text(encoding='utf-8'))['config']['reward_scale']
            rows += train_log_rows(cond, seed, run / 'updates.csv', scale)
    obs, prev = build_batch()
    print(f'batch: {tuple(obs.shape)} uint8, levels {BATCH_LEVELS}, sha256 {batch_sha256(obs, prev)}')
    for cond in ACT_CONDITIONS:
        for seed in SEEDS:
            rows += ckpt_rows(cond, seed, runs / PATHS[cond] / str(seed) / 'checkpoints' / 'final.pt', obs, prev)
    return rows


def parse_gpu(alloc_tres: str) -> str:
    """'billing=12,cpu=12,gres/gpu:v100=1,gres/gpu=1,...' -> 'v100'; exactly one GPU type must be present."""
    found = set(re.findall(r'gres/gpu:([A-Za-z0-9_]+)=', alloc_tres))
    assert len(found) == 1, f'GPU type not unique in {alloc_tres!r}'
    return found.pop()


def slurm_gpu(job_id: str) -> str:
    """GPU type of a Slurm job from sacct's allocated resources."""
    return parse_gpu(subprocess.run(['sacct', '-j', str(job_id), '-X', '-n', '-P', '-o', 'AllocTRES'],
                                    capture_output=True, text=True, check=True).stdout)


def hardware_row(cond: str, seed: int, summary: dict, gpu: str) -> dict:
    return {'condition': cond, 'seed': seed, 'host': summary['host'], 'gpu': gpu,
            'env_steps': summary['total_env_steps'], 'wall_s': summary['wall_clock_s'],
            'env_steps_per_s': summary['steps_per_s']}


def build_hardware(runs: Path = RUNS) -> list[dict]:
    rows = []
    for cond in HARDWARE_CONDITIONS:
        for seed in SEEDS:
            summary = json.loads((runs / PATHS[cond] / str(seed) / 'summary.json').read_text(encoding='utf-8'))
            rows.append(hardware_row(cond, seed, summary, slurm_gpu(summary['slurm_job_id'])))
    return rows


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(f'wrote {path}: {len(rows)} rows')


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--skip-hardware', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)  # deterministic and polite on the shared allocation
    write_csv(REPO_ROOT / 'results' / 'analysis' / 'diagnostics.csv', DIAG_FIELDS, build_diagnostics())
    if not args.skip_hardware:
        write_csv(REPO_ROOT / 'results' / 'run_hardware.csv', HW_FIELDS, build_hardware())


if __name__ == '__main__':
    main()

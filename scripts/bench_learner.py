"""GPU time of one learner update at several batch sizes, and of 10 target-network forwards (step02a).

Why: the cost model (step02b) adds learner time per env step to env time per step. The papers use
different batches (DDQN 32, PQN minibatch 128, PPO/DRND larger), and DRND also runs N = 10 fixed
random target networks, so we time each piece on the real GPU with the real network sizes.

Network: the online branch of starter MarioQNet (3 conv + 2 linear layers), uint8 inputs (4, 64, 84).
Run (GPU node): source scripts/env.sh && python scripts/bench_learner.py
"""
import csv
import statistics
import time
from dataclasses import asdict, dataclass

import torch

from ddqn import MarioQNet  # starter/ddqn.py
from src.runinfo import REPO_ROOT, git_commit, machine_info, write_json


@dataclass
class LearnerBenchConfig:
    batch_sizes: tuple = (32, 128, 256, 1024, 4096)
    num_targets: int = 10        # DRND Table 6: N = 10 target networks
    target_batch: int = 1024
    action_dim: int = 8          # len(COURSE_MOVEMENT)
    warmup: int = 10
    repeats: int = 50
    lr: float = 2.5e-4
    seed: int = 0


def new_branch(cfg: LearnerBenchConfig) -> torch.nn.Module:
    return MarioQNet((4, 64, 84), cfg.action_dim).online.cuda()


def random_batch(batch: int, cfg: LearnerBenchConfig) -> tuple[torch.Tensor, ...]:
    frames = torch.randint(0, 256, (batch, 4, 64, 84), dtype=torch.uint8, device='cuda')
    prev_action = torch.randint(0, cfg.action_dim, (batch,), device='cuda')
    action = torch.randint(0, cfg.action_dim, (batch,), device='cuda')
    target = torch.randn(batch, device='cuda')
    return frames, prev_action, action, target


def median_ms(fn, cfg: LearnerBenchConfig) -> float:
    """Median wall time of fn() in ms; synchronize so GPU work is inside the measurement."""
    for _ in range(cfg.warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(cfg.repeats):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(1e3 * (time.perf_counter() - t0))
    return statistics.median(times)


def time_update(batch: int, cfg: LearnerBenchConfig) -> float:
    """One Adam update: forward, Q(s, a) regression loss, backward, optimizer step."""
    net = new_branch(cfg)
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    frames, prev_action, action, target = random_batch(batch, cfg)

    def update():
        q = net(frames, prev_action).gather(1, action.unsqueeze(1)).squeeze(1)
        loss = torch.nn.functional.smooth_l1_loss(q, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return median_ms(update, cfg)


def time_target_forwards(cfg: LearnerBenchConfig) -> float:
    """Forward pass (no grad) of num_targets separate networks on one batch: DRND's targets stand-in."""
    nets = [new_branch(cfg) for _ in range(cfg.num_targets)]
    frames, prev_action, _, _ = random_batch(cfg.target_batch, cfg)

    @torch.no_grad()
    def forwards():
        for net in nets:
            net(frames, prev_action)
    return median_ms(forwards, cfg)


def main() -> None:
    cfg = LearnerBenchConfig()
    torch.manual_seed(cfg.seed)
    rows = [{'what': 'adam_update', 'batch': b, 'median_ms': round(time_update(b, cfg), 3)}
            for b in cfg.batch_sizes]
    rows.append({'what': f'{cfg.num_targets}_target_forwards', 'batch': cfg.target_batch,
                 'median_ms': round(time_target_forwards(cfg), 3)})
    for row in rows:
        print(row, flush=True)
    out = REPO_ROOT / 'results' / 'smoke' / 'learner_times.csv'
    with open(out, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(REPO_ROOT / 'runs' / 'bench_learner' / str(cfg.seed) / 'summary.json', {
        'config': asdict(cfg), 'git_commit': git_commit(), 'seed': cfg.seed, **machine_info(),
        'gpu': torch.cuda.get_device_name(0), 'total_env_steps': 0, 'results': rows,
        'peak_gpu_memory_bytes': torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    main()

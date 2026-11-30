"""Environment throughput and reward scale under random play (step01).

Why: the emulator runs on the CPU, and PQN/DRND want ~128 parallel envs. Before choosing num_envs
and how many CPUs a training job requests, we measure how steps/s grows with num_envs on an Ibex
allocation, and what the (shaped) training reward looks like.

Run inside an allocation:  source scripts/env.sh && python scripts/bench_env.py --num-envs 1 8 16 32
Writes results/smoke/env_throughput_cpus<C>.csv, results/smoke/reward_stats_cpus<C>.json and
runs/bench_env_cpus<C>/<seed>/summary.json (C = CPUs allocated).
"""
import argparse
import csv
import math
import os
import time
from dataclasses import asdict, dataclass

import numpy as np

from mario_env import StageTracker
from src.runinfo import REPO_ROOT, git_commit, machine_info, write_json
from src.vec_env import make_vec_env, real_info


@dataclass
class BenchConfig:
    num_envs_list: tuple = (1, 8, 16, 32)      # override with --num-envs
    min_total_steps: int = 20_000              # env steps summed over all envs, per size
    warmup_vector_steps: int = 50              # not timed: lets workers start and caches warm up
    stats_num_envs: int = 16                   # size used for the reward-statistics run
    stats_total_steps: int = 50_000
    big_reward: float = 100.0                  # "large" reward threshold, e.g. the 500 stage bonus
    seed: int = 0


def process_cpu_seconds(pids: list[int]) -> float:
    """User + system CPU time of the given processes, from /proc/<pid>/stat (fields 14 and 15)."""
    total_ticks = 0
    for pid in pids:
        with open(f'/proc/{pid}/stat') as f:
            fields = f.read().rsplit(')', 1)[1].split()  # skip "pid (name)", names may contain spaces
        total_ticks += int(fields[11]) + int(fields[12])
    return total_ticks / os.sysconf('SC_CLK_TCK')


def measure_throughput(num_envs: int, cfg: BenchConfig, cpus: int) -> dict:
    """Random actions; time `ceil(min_total_steps / num_envs)` vector steps after a warm-up."""
    envs = make_vec_env(num_envs, seed=cfg.seed)
    envs.reset(seed=cfg.seed)
    pids = [os.getpid()] + [p.pid for p in getattr(envs, 'processes', [])]
    for _ in range(cfg.warmup_vector_steps):
        envs.step(envs.action_space.sample())
    vector_steps = math.ceil(cfg.min_total_steps / num_envs)
    cpu_before, t0 = process_cpu_seconds(pids), time.perf_counter()
    for _ in range(vector_steps):
        envs.step(envs.action_space.sample())
    wall = time.perf_counter() - t0
    cpu_used = process_cpu_seconds(pids) - cpu_before
    envs.close()
    total_steps = vector_steps * num_envs
    return {'num_envs': num_envs, 'total_steps': total_steps, 'wall_s': round(wall, 2),
            'steps_per_s': round(total_steps / wall, 1),
            'steps_per_s_per_env': round(total_steps / wall / num_envs, 1),
            'cpu_util': round(cpu_used / (wall * cpus), 3)}  # 1.0 = all allocated CPUs busy


def describe(values: np.ndarray) -> dict:
    q = np.percentile(values, [0, 5, 25, 50, 75, 95, 100])
    return {'count': int(values.size), 'mean': round(float(values.mean()), 2),
            **{f'p{p}': round(float(v), 2) for p, v in zip((0, 5, 25, 50, 75, 95, 100), q)}}


def reward_stats(cfg: BenchConfig) -> dict:
    """Random play with shaped=True (as in training): reward scale, deaths, episode lengths, max x."""
    n = cfg.stats_num_envs
    envs = make_vec_env(n, seed=cfg.seed)
    _, infos = envs.reset(seed=cfg.seed)
    no_done = np.zeros(n, dtype=bool)
    keys = ('world', 'stage', 'x_pos', 'flag_get')

    def info_dicts(done: np.ndarray) -> list[dict]:
        columns = {k: real_info(infos, k, done) for k in keys}
        return [{k: columns[k][i] for k in keys} for i in range(n)]

    trackers = [StageTracker(d) for d in info_dicts(no_done)]  # reuse starter's x / stage bookkeeping
    lengths, rewards, death_rewards, stall_rewards, episodes = np.zeros(n, int), [], [], [], []
    for _ in range(math.ceil(cfg.stats_total_steps / n)):
        _, reward, terminated, truncated, infos = envs.step(envs.action_space.sample())
        done = terminated | truncated
        rewards.append(reward)
        life_lost = real_info(infos, 'life_lost', done, default=False).astype(bool)
        stalled = real_info(infos, 'killed_by_stall', done, default=False).astype(bool)
        # Game over = life counter wrapped to 255. The episode can end one step AFTER the step that
        # lost the last life (info['life'] lags by one step), so test the counter, not life_lost.
        game_over = done & (real_info(infos, 'lives', done) == 255)
        death_rewards.extend(reward[life_lost])
        stall_rewards.extend(reward[stalled & ~life_lost])
        lengths += 1
        for i, step_info in enumerate(info_dicts(done)):
            trackers[i].update(step_info)
        reset_infos = info_dicts(no_done)
        for i in np.flatnonzero(done):
            reason = 'game_over' if game_over[i] else 'stall' if stalled[i] else 'other'
            reason = 'truncated' if truncated[i] else reason
            episodes.append({'length': int(lengths[i]), 'stage': trackers[i].stage_name(),
                             'max_x': trackers[i].max_x, 'cleared': trackers[i].cleared, 'end': reason})
            lengths[i] = 0
            trackers[i] = StageTracker(reset_infos[i])
    envs.close()
    r = np.concatenate(rewards)
    big = r[r > cfg.big_reward]
    furthest = max(episodes, key=lambda e: (e['cleared'], e['max_x']))
    return {
        'num_envs': n, 'total_steps': int(r.size),
        'reward_per_step': describe(r),
        'reward_gt_big': {'threshold': cfg.big_reward, 'count': int(big.size),
                          'fraction': float(big.size / r.size), 'values': sorted(big.tolist())},
        'reward_on_life_lost': describe(np.array(death_rewards)) if death_rewards else None,
        'reward_on_stall_kill': describe(np.array(stall_rewards)) if stall_rewards else None,
        'episode_length': describe(np.array([e['length'] for e in episodes])),
        'episode_end_reasons': {k: sum(e['end'] == k for e in episodes)
                                for k in ('stall', 'game_over', 'truncated', 'other')},
        'episode_max_x': describe(np.array([e['max_x'] for e in episodes])),
        'furthest': furthest, 'stages_cleared_total': sum(e['cleared'] for e in episodes),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-envs', type=int, nargs='+', default=list(BenchConfig.num_envs_list))
    cfg = BenchConfig(num_envs_list=tuple(parser.parse_args().num_envs))
    machine = machine_info()
    cpus = machine['cpus_allocated']
    t_start = time.perf_counter()
    rows = []
    for num_envs in cfg.num_envs_list:  # sizes above `cpus` oversubscribe the cores on purpose
        rows.append(measure_throughput(num_envs, cfg, cpus))
        print(rows[-1], flush=True)
    stats = reward_stats(cfg)
    print({k: stats[k] for k in ('reward_per_step', 'reward_gt_big', 'reward_on_life_lost',
                                 'episode_length', 'episode_end_reasons', 'furthest')}, flush=True)

    out = REPO_ROOT / 'results' / 'smoke'
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f'env_throughput_cpus{cpus}.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / f'reward_stats_cpus{cpus}.json', stats)
    write_json(REPO_ROOT / 'runs' / f'bench_env_cpus{cpus}' / str(cfg.seed) / 'summary.json', {
        'config': asdict(cfg), 'git_commit': git_commit(), 'seed': cfg.seed, **machine,
        'total_env_steps': sum(r['total_steps'] for r in rows) + stats['total_steps'],
        'wall_clock_s': round(time.perf_counter() - t_start, 1),
        'steps_per_s': {r['num_envs']: r['steps_per_s'] for r in rows},
        'peak_gpu_memory_bytes': 0,  # this script does not use the GPU
        'throughput': rows})
    print('BENCH_DONE', flush=True)


if __name__ == '__main__':
    main()

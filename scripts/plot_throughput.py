"""Plot env throughput vs. num_envs for every allocation benchmarked by scripts/bench_env.py.

Reads results/smoke/env_throughput_cpus<C>.csv and writes results/smoke/env_throughput.png.
The dashed line per allocation is ideal linear scaling: num_envs x (steps/s with 1 env).
Run: source scripts/env.sh && python scripts/plot_throughput.py
"""
import csv
import json

import matplotlib

matplotlib.use('Agg')  # no display on Ibex nodes
import matplotlib.pyplot as plt

from src.runinfo import REPO_ROOT

SERIES_COLORS = ['#257de0', '#f47230']  # categorical slots 1-2 (blue, orange), fixed order
TEXT_SECONDARY = '#6b6b6b'


def load(path) -> list[dict]:
    with open(path) as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def main() -> None:
    out = REPO_ROOT / 'results' / 'smoke'
    files = sorted(out.glob('env_throughput_cpus*.csv'), key=lambda p: int(p.stem.split('cpus')[1]))
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    for color, path in zip(SERIES_COLORS, files):
        cpus = int(path.stem.split('cpus')[1])
        summary = REPO_ROOT / 'runs' / f'bench_env_cpus{cpus}' / '0' / 'summary.json'
        cpu_model = json.loads(summary.read_text())['cpu_model'].replace(' Processor', '')
        rows = load(path)
        n = [r['num_envs'] for r in rows]
        sps = [r['steps_per_s'] for r in rows]
        ideal = [k * rows[0]['steps_per_s'] / rows[0]['num_envs'] for k in n]
        ax.plot(n, ideal, color=color, lw=1, ls='--', alpha=0.6)
        ax.plot(n, sps, color=color, lw=2, marker='o', ms=6, label=f'{cpus} CPUs, {cpu_model}')
        ax.annotate(f'{sps[-1]:,.0f}', (n[-1], sps[-1]), xytext=(6, -4), textcoords='offset points',
                    fontsize=8, color='black')
    ax.plot([], [], color=TEXT_SECONDARY, lw=1, ls='--', label='ideal linear (1-env rate × N)')
    ax.set_xlabel('number of parallel envs N')
    ax.set_ylabel('env steps per second (summed over envs)')
    ax.set_title('Mario env throughput, random actions', loc='left', fontsize=11)
    ax.set_xticks(sorted({r['num_envs'] for p in files for r in load(p)}))
    ax.set_ylim(bottom=0)
    ax.grid(axis='y', color='#e6e6e6', lw=0.8)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    fig.tight_layout()
    fig.savefig(out / 'env_throughput.png')
    print('saved', out / 'env_throughput.png')


if __name__ == '__main__':
    main()

"""DRND smoke test, Part A (step 04): does the bonus fall with the visit count n? DRND vs. RND, no RL.

Why: DRND's claim (§4.3, §5.1 Fig. 4) is that its bonus tracks visit counts better than RND's, with
b2 ~ 1/sqrt(n) (Lemma 4.3). Before building PPO + DRND we check this on Mario frames.
A stream of states with very uneven visit counts comes from the pretrained starter policy plus
epsilon-greedy noise: the start of 1-1 is seen in every episode, later screens rarely. States are
binned by (stage, x // 64). The predictor is trained online on the stream in visit order, as an agent
would train it, and the bonus per bin is compared with n at several checkpoints.

Run (CPU node): source scripts/env.sh && python scripts/bench_drnd.py
"""
import json
from dataclasses import asdict, dataclass

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from agent import load_agent  # starter
from mario_env import make_env, seed_everything
from src.drnd import DRND, RunningMeanStd, normalise
from src.runinfo import REPO_ROOT, git_commit, machine_info
from src.vec_env import HeldOutGuard, LifeInfo

OUT = REPO_ROOT / 'results' / 'smoke'


@dataclass(frozen=True)
class DRNDBenchConfig:
    stream_steps: int = 100_000
    epsilon: float = 0.1          # random-action probability on top of the pretrained greedy policy
    batch: int = 128              # frames per predictor update ("rollout")
    epochs: int = 4               # K, Table 6
    lr: float = 1e-4              # Table 6, Atari
    checkpoints: tuple = (10_000, 25_000, 50_000, 100_000)
    bin_px: int = 64
    samples_per_bin: int = 32     # frames per bin used to measure its mean bonus
    int_gamma: float = 0.99       # authors' IntGamma, for the bonus normalisation (train.py l.207-213)
    seed: int = 0


def collect_stream(cfg: DRNDBenchConfig) -> dict:
    """Newest frame, bin label and extrinsic reward of every step; 2-1 guard on."""
    agent, actions = load_agent(REPO_ROOT / 'starter' / 'pretrained.pt')
    env, rng = HeldOutGuard(LifeInfo(make_env(start='1-1', actions=actions))), np.random.default_rng(cfg.seed)
    frames, bins, rewards = [], [], []
    obs, info, prev = *env.reset(), 0
    for _ in range(cfg.stream_steps):
        greedy = agent.select_action(np.asarray(obs), prev, step=0, exploit_only=True)
        prev = int(rng.integers(len(actions))) if rng.random() < cfg.epsilon else greedy
        obs, reward, terminated, truncated, info = env.step(prev)
        x = int(info['x_pos'])
        frames.append(np.asarray(obs)[-1])
        bins.append(f"{info['world']}-{info['stage']}:{(x if x < 32768 else 0) // cfg.bin_px:03d}")
        rewards.append(reward)
        if terminated or truncated:
            obs, info, prev = *env.reset(), 0
    return {'frames': np.stack(frames), 'bins': np.array(bins), 'rewards': np.array(rewards)}


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation of average ranks (ties share their mean rank)."""
    def ranks(v):
        _, inv, counts = np.unique(v, return_inverse=True, return_counts=True)
        return (np.cumsum(counts) - (counts - 1) / 2)[inv]
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def train_and_measure(model: DRND, stream: dict, cfg: DRNDBenchConfig) -> dict:
    """Online training in visit order; per checkpoint: n and mean b, b1, b2 per bin; plus online bonuses."""
    torch.manual_seed(cfg.seed)
    opt, rms, rng = torch.optim.Adam(model.predictor.parameters(), lr=cfg.lr), RunningMeanStd((1, 64, 84)), np.random.default_rng(cfg.seed)
    online_b, results = [], {}
    for start in range(0, cfg.stream_steps, cfg.batch):
        frames = stream['frames'][start:start + cfg.batch]
        rms.update(frames[:, None])  # authors update obs_rms per rollout (train.py l.244)
        x = normalise(frames, rms)
        online_b.append(model.bonus(x)['b'].numpy())  # what the agent would receive, before this update
        for _ in range(cfg.epochs):
            opt.zero_grad()
            model.loss(x).backward()
            opt.step()
        seen = start + len(frames)
        for ckpt in (c for c in cfg.checkpoints if start < c <= seen):  # first batch that reaches c
            bins, labels, n = stream['bins'][:seen], *np.unique(stream['bins'][:seen], return_counts=True)
            rows = []
            for label, count in zip(labels, n):
                idx = rng.choice(np.flatnonzero(bins == label), min(count, cfg.samples_per_bin), replace=False)
                terms = model.bonus(normalise(stream['frames'][idx], rms))
                rows.append({'bin': str(label), 'n': int(count), **{k: float(v.mean()) for k, v in terms.items()}})
            results[ckpt] = {'steps_seen': seen, 'bins': rows, **{f'spearman_{k}_n': spearman(np.array([r[k] for r in rows]), n)
                                              for k in ('b', 'b1', 'b2')}}
    return {'checkpoints': results, 'online_bonus': np.concatenate(online_b)}


def normalised_bonus(b: np.ndarray, gamma: float) -> np.ndarray:
    """Bonus / std of the discounted intrinsic return (authors' train.py l.207-213, single env, whole stream)."""
    returns, acc = np.empty_like(b), 0.0
    for t, r in enumerate(b):
        acc = acc * gamma + r  # RewardForwardFilter, utils.py l.68-78
        returns[t] = acc
    return b / returns.std()


def plot(runs: dict, cfg: DRNDBenchConfig) -> None:
    rows = [('DRND', 'b'), ('DRND', 'b2'), ('RND', 'b')]
    fig, axes = plt.subplots(len(rows), len(cfg.checkpoints), figsize=(14, 9), sharex=True)
    for (name, key), ax_row in zip(rows, axes):
        for ckpt, ax in zip(cfg.checkpoints, ax_row):
            res = runs[name]['checkpoints'][ckpt]
            n, b = np.array([r['n'] for r in res['bins']]), np.array([r[key] for r in res['bins']])
            c = np.exp(np.mean(np.log(b) + 0.5 * np.log(n)))  # least squares fit of log b = log c - 0.5 log n
            ax.loglog(n, b, 'o', color='#257de0', markersize=4, alpha=0.7)
            grid = np.logspace(0, np.log10(n.max()), 50)
            ax.loglog(grid, c / np.sqrt(grid), '--', color='#f47230', label='c / sqrt(n)')
            ax.set_title(f'{name} {key}, {ckpt // 1000}k steps, Spearman {res[f"spearman_{key}_n"]:.2f}', fontsize=9)
            ax.set_xlabel('visits n per (stage, x//64) bin') if key == 'b' and name == 'RND' else None
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / 'drnd_bonus_vs_n.png', dpi=110)


def main() -> None:
    cfg = DRNDBenchConfig()
    seed_everything(cfg.seed)
    rnd = DRND(num_targets=1, alpha=1.0)  # §4.5: N = 1, alpha = 1 must give the RND bonus ||f_theta - f_bar||^2
    x = torch.randn(5, 1, 64, 84)
    assert torch.allclose(rnd.bonus(x)['b'], (rnd.predictor(x) - rnd.targets[0](x)).pow(2).sum(1)), 'not RND'
    stream = collect_stream(cfg)
    print('stream:', len(stream['bins']), 'steps,', len(set(stream['bins'])), 'bins', flush=True)
    runs = {'DRND': train_and_measure(DRND(10, 0.9), stream, cfg), 'RND': train_and_measure(DRND(1, 1.0), stream, cfg)}
    plot(runs, cfg)
    r = stream['rewards']
    summary = {'config': asdict(cfg), 'git_commit': git_commit(), **machine_info(),
               'stream': {'bins': len(set(stream['bins'])), 'stages': sorted({b[:3] for b in stream['bins']}),
                          'extrinsic_mean': float(r.mean()), 'extrinsic_std': float(r.std()),
                          'extrinsic_abs_p95': float(np.percentile(np.abs(r), 95))}}
    for name, run in runs.items():
        nb = normalised_bonus(run['online_bonus'], cfg.int_gamma)
        summary[name] = {'normalised_bonus': {'mean': float(nb.mean()), 'p95': float(np.percentile(nb, 95))},
                         **{str(c): {k: v for k, v in res.items() if k != 'bins'} for c, res in run['checkpoints'].items()}}
        summary[name + '_bins'] = {str(c): res['bins'] for c, res in run['checkpoints'].items()}
    (OUT / 'drnd_bonus.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if not k.endswith('_bins')}, indent=1))


if __name__ == '__main__':
    main()

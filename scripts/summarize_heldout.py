"""Per-episode held-out rows -> results/heldout/summary.csv, one row per (condition, seed, checkpoint) (step 12a).

Why: scripts/eval_heldout.py --summarize averages over seeds; the report needs every seed's numbers, never
averaged over seeds, so this summary keeps one row per checkpoint. It reads only the per-episode file that
eval_heldout.py writes (ROW_FIELDS) and computes nothing else. The random reference has condition "random"
and an empty seed and checkpoint.

Step 12b: eval_heldout.py records every final.pt as 5,000,000 env steps (parse_env_steps), but a PQN run ends
at 5,000,192 (its last rollout overshoots). For final.pt the summary therefore takes checkpoint_env_steps from
the run's own summary.json (total_env_steps), two folders up from the checkpoint. The per-episode file keeps
the value it was written with; only the summary changes.

Step 13b: the plain command rebuilds the committed summary.csv, also on a fresh clone without Ibex.
- The default input is both per-episode files: the main evaluation and the supplementary ddqn_g099 one (prereg §k).
- A `role` column marks ddqn_g099 as supplementary (step 12c made it with an ad-hoc call).
- The per-episode files record checkpoints as absolute paths in Omar's Ibex checkout. summary.json is in git, so it is
  read from this repo's own runs/ tree first, and from the recorded path only if the repo has no copy.

Run: source scripts/env.sh && python scripts/summarize_heldout.py [--episodes FILE ...] [--out FILE]
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from src.runinfo import REPO_ROOT

FIELDS = ['condition', 'seed', 'checkpoint', 'checkpoint_env_steps', 'n_episodes', 'max_x_mean', 'max_x_min',
          'max_x_max', 'completion_rate', 'role']
SUPPLEMENTARY = ('ddqn_g099',)  # prereg §k: shown next to the official baseline, never instead of it
HELDOUT = REPO_ROOT / 'results' / 'heldout'
DEFAULT_EPISODES = [HELDOUT / 'heldout_2-1.csv', HELDOUT / 'heldout_2-1_ddqn_g099.csv']


def run_summary(checkpoint: str) -> Path:
    """summary.json of the run that saved this checkpoint: this repo's copy (runs/<run>/summary.json is in git)
    if the recorded path has a runs/ part, else next to the recorded path (two folders up)."""
    if '/runs/' in checkpoint:
        in_repo = REPO_ROOT / 'runs' / Path(checkpoint.split('/runs/', 1)[1]).parent.parent / 'summary.json'
        if in_repo.is_file():
            return in_repo
    return Path(checkpoint).parent.parent / 'summary.json'


def final_env_steps(checkpoint: str) -> int:
    """total_env_steps from runs/<run>/summary.json for runs/<run>/checkpoints/final.pt; fails if it is missing."""
    summary = run_summary(checkpoint)
    assert summary.is_file(), f'no summary.json next to {checkpoint}'
    return int(json.loads(summary.read_text(encoding='utf-8'))['total_env_steps'])


def checkpoint_env_steps(checkpoint: str, recorded: str) -> str:
    """The env steps a checkpoint was saved at: summary.json for final.pt, else the recorded value (step_N.pt)."""
    return str(final_env_steps(checkpoint)) if Path(checkpoint).name == 'final.pt' else recorded


def summarize(rows: list[dict]) -> list[dict]:
    """Episode rows (eval_heldout.ROW_FIELDS, as read from csv) -> one summary row per checkpoint, file order."""
    groups = defaultdict(list)  # insertion order = first appearance in the per-episode file
    for r in rows:
        groups[(r['condition'], r['seed'], r['checkpoint'], r['env_steps'])].append(r)
    out = []
    for (cond, seed, ckpt, env_steps), eps in groups.items():
        episodes = sorted(int(e['episode']) for e in eps)
        assert episodes == list(range(len(eps))), f'{cond}/{seed}/{ckpt}: episodes {episodes}'  # each once
        max_x = [int(e['max_x']) for e in eps]
        out.append({'condition': cond, 'seed': seed, 'checkpoint': ckpt,
                    'checkpoint_env_steps': checkpoint_env_steps(ckpt, env_steps),
                    'n_episodes': len(eps), 'max_x_mean': f'{sum(max_x) / len(eps):.1f}',
                    'max_x_min': min(max_x), 'max_x_max': max(max_x),
                    'completion_rate': f'{sum(int(e["completed"]) for e in eps) / len(eps):.3f}',
                    'role': 'supplementary' if cond in SUPPLEMENTARY else 'main'})
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--episodes', type=Path, nargs='+', default=DEFAULT_EPISODES)
    p.add_argument('--out', type=Path, default=HELDOUT / 'summary.csv')
    args = p.parse_args()
    rows = []
    for path in args.episodes:  # summarized file by file, so rows keep each file's order
        with path.open(encoding='utf-8', newline='') as f:
            rows += summarize(list(csv.DictReader(f)))
    summary = rows
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(summary)
    print(f'wrote {args.out}: {len(summary)} rows from {", ".join(e.name for e in args.episodes)}')


if __name__ == '__main__':
    main()

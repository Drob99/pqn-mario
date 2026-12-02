"""Score Experiment B from completed 5M-step runs and apply preregistration §f.

Run after the workstation sweep ends:
    source scripts/env.sh
    python scripts/analyse_lambda_sweep.py

Prefer the raw cand5m episodes when available. In a fresh clone, fall back to the
published per-seed scores in results/smoke/cand5m.json and mark that provenance.
An incomplete three-seed condition receives no verdict.
"""
import csv
import json
import statistics
from pathlib import Path

from src.runinfo import REPO_ROOT

RUNS = REPO_ROOT / 'runs'
OUT = REPO_ROOT / 'results' / 'analysis'
SEEDS = (0, 1, 2)
TOTAL = 5_000_000
LAST = 500_000
LAMBDA = {'lam0': 0.0, 'lam035': 0.35, 'lam050': 0.5,
          'lam090': 0.9, 'lam100': 1.0}


def score_run(path: Path, expected_lambda: float) -> float | None:
    """Mirror analyse_cand5m.py: E is the last episode's logged env step."""
    summary_path, episodes_path = path / 'summary.json', path / 'episodes.csv'
    if not summary_path.exists() or not episodes_path.exists():
        return None
    summary = json.loads(summary_path.read_text())
    if summary['total_env_steps'] < TOTAL or summary.get('stopped_nonfinite_at') is not None:
        return None
    actual_lambda = float(summary['config']['lam'])
    if actual_lambda != expected_lambda:
        raise ValueError(f'{path}: expected lambda {expected_lambda}, got {actual_lambda}')
    with episodes_path.open(newline='') as f:
        episodes = [(int(row['env_steps']), float(row['stages_cleared']))
                    for row in csv.DictReader(f)]
    if not episodes:
        raise ValueError(f'{episodes_path}: no episodes')
    end = max(step for step, _ in episodes)
    last = [stages for step, stages in episodes if end - LAST < step <= end]
    if not last:
        raise ValueError(f'{episodes_path}: no episodes in final 500k')
    return statistics.mean(last)


def method_scores() -> tuple[dict[int, float], str]:
    raw = {seed: score_run(RUNS / 'cand5m_pqn' / 'ln_on' / str(seed), 0.65)
           for seed in SEEDS}
    if all(value is not None for value in raw.values()):
        return raw, 'runs/cand5m_pqn/ln_on/*/episodes.csv'
    published = json.loads((REPO_ROOT / 'results/smoke/cand5m.json').read_text())['facts']
    return {seed: published[f'cand5m_pqn/ln_on/{seed}']['S (last 500k)']
            for seed in SEEDS}, 'results/smoke/cand5m.json (published scores)'


def criterion(candidate: dict[int, float], method: dict[int, float]) -> dict:
    a = [candidate[seed] for seed in SEEDS]
    b = [method[seed] for seed in SEEDS]
    diff = statistics.mean(a) - statistics.mean(b)
    threshold = max(max(a) - min(a), max(b) - min(b))
    candidate_wins = all(x > y for x, y in zip(a, b)) and diff > threshold
    method_wins = all(y > x for x, y in zip(a, b)) and -diff > threshold
    verdict = ('candidate beats pqn' if candidate_wins else
               'pqn beats candidate' if method_wins else
               'no difference by our criterion')
    return {'candidate_mean_S': statistics.mean(a), 'pqn_mean_S': statistics.mean(b),
            'difference': diff, 'larger_spread': threshold,
            'all_three_pairs_candidate_higher': all(x > y for x, y in zip(a, b)),
            'all_three_pairs_pqn_higher': all(y > x for x, y in zip(a, b)),
            'verdict': verdict}


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    method, method_source = method_scores()
    scores = [{'condition': 'pqn', 'lambda': 0.65, 'seed': seed,
               'S_last_500k': method[seed], 'source': method_source}
              for seed in SEEDS]
    verdicts = []
    for name, lam in LAMBDA.items():
        path = RUNS / 'var_lambda' / name
        candidate = {seed: score_run(path / str(seed), lam) for seed in SEEDS}
        for seed, value in candidate.items():
            scores.append({'condition': name.replace('lam', 'pqn_lambda', 1),
                           'lambda': lam, 'seed': seed, 'S_last_500k': value,
                           'source': str((path / str(seed) / 'episodes.csv').relative_to(REPO_ROOT))})
        row = {'condition': name, 'lambda': lam,
               'missing_seeds': ','.join(str(seed) for seed, value in candidate.items() if value is None)}
        if not row['missing_seeds']:
            row.update(criterion(candidate, method))
        else:
            row['verdict'] = 'pending: incomplete three-seed condition'
        verdicts.append(row)
    write_csv(OUT / 'lambda_sweep_scores.csv', scores,
              ['condition', 'lambda', 'seed', 'S_last_500k', 'source'])
    write_csv(OUT / 'lambda_sweep_verdicts.csv', verdicts,
              ['condition', 'lambda', 'missing_seeds', 'candidate_mean_S', 'pqn_mean_S',
               'difference', 'larger_spread', 'all_three_pairs_candidate_higher',
               'all_three_pairs_pqn_higher', 'verdict'])
    print(f'Method source: {method_source}')
    for row in verdicts:
        print(f"{row['condition']}: {row['verdict']}")


if __name__ == '__main__':
    main()

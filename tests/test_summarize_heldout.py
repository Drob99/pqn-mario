"""Checks of scripts/summarize_heldout.py on a hand-made per-episode file (step 12a).

Why: summary.csv is what the report quotes for 2-1, so each (condition, seed, checkpoint) must keep its own
row (never averaged over seeds), with mean / min / max of max_x and the completion rate computed by hand here.
Run: source scripts/env.sh && python tests/test_summarize_heldout.py
"""
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.eval_heldout import ROW_FIELDS
from scripts.summarize_heldout import FIELDS, summarize
from src.runinfo import REPO_ROOT


def episodes(cond, seed, ckpt, env_steps, max_x, completed):
    return [{'condition': cond, 'seed': seed, 'env_steps': env_steps, 'checkpoint': ckpt, 'episode': str(i),
             'n_noops': '0', 'max_x': str(x), 'completed': str(c), 'steps': '10', 'wall_s': '0.1'}
            for i, (x, c) in enumerate(zip(max_x, completed))]


ROWS = (episodes('pqn', '0', 'a/final.pt', '5000000', [100, 200, 600], [0, 0, 1])
        + episodes('pqn', '1', 'b/final.pt', '5000000', [300, 300, 300], [0, 0, 0])
        + episodes('random', '', '', '', [50, 70, 90], [0, 0, 0]))


def test_rows() -> None:
    s = summarize(ROWS)
    assert [(r['condition'], r['seed']) for r in s] == [('pqn', '0'), ('pqn', '1'), ('random', '')]  # per seed
    assert (s[0]['max_x_mean'], s[0]['max_x_min'], s[0]['max_x_max'], s[0]['completion_rate']) == \
        ('300.0', 100, 600, '0.333'), s[0]
    assert (s[0]['n_episodes'], s[0]['checkpoint_env_steps'], s[0]['checkpoint']) == (3, '5000000', 'a/final.pt')
    assert (s[2]['max_x_mean'], s[2]['checkpoint']) == ('70.0', ''), s[2]
    print('passed test_rows')


def test_duplicate_episode_fails() -> None:
    try:
        summarize(ROWS + ROWS[:1])
    except AssertionError:
        print('passed test_duplicate_episode_fails')
    else:
        raise AssertionError('an episode counted twice was accepted')


def test_cli() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp) / 'ep.csv', Path(tmp) / 'summary.csv'
        with src.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=ROW_FIELDS)  # the file eval_heldout.py writes
            w.writeheader()
            w.writerows(ROWS)
        subprocess.run([sys.executable, str(REPO_ROOT / 'scripts' / 'summarize_heldout.py'), '--episodes', str(src),
                        '--out', str(out)], check=True, cwd=REPO_ROOT)
        with out.open(newline='') as f:
            got = list(csv.DictReader(f))
        assert list(got[0]) == FIELDS and len(got) == 3, got
    print('passed test_cli')


if __name__ == '__main__':
    test_rows()
    test_duplicate_episode_fails()
    test_cli()
    print('SUMMARIZE_HELDOUT_TESTS_OK')

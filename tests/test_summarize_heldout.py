"""Checks of scripts/summarize_heldout.py on a hand-made per-episode file (step 12a).

Why: summary.csv is what the report quotes for 2-1, so each (condition, seed, checkpoint) must keep its own
row (never averaged over seeds), with mean / min / max of max_x and the completion rate computed by hand here.
Step 12b: final.pt rows take checkpoint_env_steps from the run's summary.json (eval_heldout records 5,000,000
for every final.pt; a PQN run ends at 5,000,192), so the hand-made rows live in a temporary runs/ tree.
Step 13b: a recorded path from another machine resolves to this repo's runs/ copy, and the plain command rebuilds
the committed results/heldout/summary.csv byte for byte.
Run: source scripts/env.sh && python tests/test_summarize_heldout.py
"""
import csv
import json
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


def make_run(root: Path, name: str, total_env_steps: int) -> str:
    """A run folder with summary.json; returns the path of its (never opened) checkpoints/final.pt."""
    (root / name / 'checkpoints').mkdir(parents=True)
    (root / name / 'summary.json').write_text(json.dumps({'total_env_steps': total_env_steps}))
    return str(root / name / 'checkpoints' / 'final.pt')


RUNS = Path(tempfile.mkdtemp())  # removed at the end of __main__
A, B = make_run(RUNS, 'a', 5_000_192), make_run(RUNS, 'b', 5_000_192)
ROWS = (episodes('pqn', '0', A, '5000000', [100, 200, 600], [0, 0, 1])
        + episodes('pqn', '1', B, '5000000', [300, 300, 300], [0, 0, 0])
        + episodes('random', '', '', '', [50, 70, 90], [0, 0, 0]))


def test_rows() -> None:
    s = summarize(ROWS)
    assert [(r['condition'], r['seed']) for r in s] == [('pqn', '0'), ('pqn', '1'), ('random', '')]  # per seed
    assert (s[0]['max_x_mean'], s[0]['max_x_min'], s[0]['max_x_max'], s[0]['completion_rate']) == \
        ('300.0', 100, 600, '0.333'), s[0]
    assert (s[0]['n_episodes'], s[0]['checkpoint_env_steps'], s[0]['checkpoint']) == (3, '5000192', A)
    assert (s[2]['max_x_mean'], s[2]['checkpoint']) == ('70.0', ''), s[2]
    print('passed test_rows')


def test_final_env_steps_from_summary() -> None:
    """final.pt: summary.json wins over the recorded 5,000,000; step_N.pt keeps its value; no summary.json fails."""
    step = str(Path(A).with_name('step_00250368.pt'))
    s = summarize(episodes('pqn', '0', step, '250368', [1], [0]) + episodes('pqn', '0', A, '5000000', [1], [0]))
    assert [r['checkpoint_env_steps'] for r in s] == ['250368', '5000192'], s
    orphan = str(RUNS / 'no_summary' / 'checkpoints' / 'final.pt')
    try:
        summarize(episodes('pqn', '2', orphan, '5000000', [1], [0]))
    except AssertionError:
        print('passed test_final_env_steps_from_summary')
    else:
        raise AssertionError('a final.pt without summary.json was accepted')


def test_summary_json_from_repo() -> None:
    """A final.pt recorded under another machine's checkout reads summary.json from this repo's runs/ (in git)."""
    elsewhere = '/not/this/machine/cs224-mario/runs/cand5m_pqn/ln_on/1/checkpoints/final.pt'
    s = summarize(episodes('pqn', '1', elsewhere, '5000000', [1], [0]))
    assert s[0]['checkpoint_env_steps'] == '5000192' and s[0]['checkpoint'] == elsewhere, s
    assert summarize(episodes('ddqn_g099', '0', elsewhere, '5000000', [1], [0]))[0]['role'] == 'supplementary'
    print('passed test_summary_json_from_repo')


def test_default_rebuilds_committed_summary() -> None:
    """The plain command (both per-episode files by default) gives the committed summary.csv byte for byte."""
    committed = REPO_ROOT / 'results' / 'heldout' / 'summary.csv'
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / 'summary.csv'
        subprocess.run([sys.executable, str(REPO_ROOT / 'scripts' / 'summarize_heldout.py'), '--out', str(out)],
                       check=True, cwd=REPO_ROOT, capture_output=True)
        assert out.read_bytes() == committed.read_bytes(), 'summary.csv differs from the committed file'
    print('passed test_default_rebuilds_committed_summary')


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
    import shutil
    try:
        test_rows()
        test_final_env_steps_from_summary()
        test_duplicate_episode_fails()
        test_cli()
        test_summary_json_from_repo()
        test_default_rebuilds_committed_summary()
    finally:
        shutil.rmtree(RUNS)
    print('SUMMARIZE_HELDOUT_TESTS_OK')

"""Copy the training logs into git (results/data/, gzipped) so teammates without Ibex can re-run the analysis.

Why: runs/ is git-ignored except summary.json, but every analysis script reads runs/<exp>/.../updates.csv
and episodes.csv. This script packs those two files per run into results/data/<same path>.csv.gz, and
unpacks them back into runs/ on a fresh clone. Checkpoints (*.pt) stay out of git.

Export (Ibex, after runs finish):  python scripts/export_data.py
Unpack (fresh clone):              python scripts/export_data.py --unpack
"""
import argparse
import gzip
import shutil

from src.runinfo import REPO_ROOT

EXPERIMENTS = ('cand5m_pqn', 'cand5m_ddqn', 'ddqn_g099', 'var_lambda', 'var_epochs', 'pqn_smoke', 'pqn_diag', 'pqn_mario',
               'pqn_stress', 'ddqn_ref', 'ddqn_explore_go', 'lambda_decay', 'lambda_hold',
               'lambda_schedules')
LOGS = ('updates.csv', 'episodes.csv')  # DDQN runs have no updates.csv
RUNS, DATA = REPO_ROOT / 'runs', REPO_ROOT / 'results' / 'data'


def export() -> None:
    """Only finished runs (summary.json is written last), so a run still training is never half-exported."""
    for exp in EXPERIMENTS:
        for summary in sorted((RUNS / exp).rglob('summary.json')):
            for name in LOGS:
                src = summary.parent / name
                if not src.exists():
                    continue
                dst = DATA / src.relative_to(RUNS).with_suffix('.csv.gz')
                dst.parent.mkdir(parents=True, exist_ok=True)
                # mtime=0: the same CSV always gives the same bytes, so re-exporting does not change git
                with open(src, 'rb') as f, open(dst, 'wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as g:
                    shutil.copyfileobj(f, g)
                print(f'{src.relative_to(REPO_ROOT)} -> {dst.relative_to(REPO_ROOT)}')


def unpack() -> None:
    """Never overwrites: on Ibex runs/ already holds the originals."""
    for gz in sorted(DATA.rglob('*.csv.gz')):
        dst = RUNS / gz.relative_to(DATA).with_suffix('')  # x.csv.gz -> x.csv
        if dst.exists():
            print(f'exists, kept: {dst.relative_to(REPO_ROOT)}')
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(gz, 'rb') as g, open(dst, 'wb') as f:
            shutil.copyfileobj(g, f)
        print(f'{gz.relative_to(REPO_ROOT)} -> {dst.relative_to(REPO_ROOT)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--unpack', action='store_true', help='results/data/*.csv.gz -> runs/*.csv')
    unpack() if parser.parse_args().unpack else export()

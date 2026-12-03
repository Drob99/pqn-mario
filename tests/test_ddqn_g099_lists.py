"""ddqn_g099 in the condition lists of the export, held-out and diagnostics scripts (step 12d).

Why: in step 12c the three scripts did not list ddqn_g099, so its rows were made by extending the lists at runtime.
Now each script lists it, and a fresh clone can regenerate every frozen file with the scripts as committed. Each
test checks the list entry and what the script then does with it, on temporary folders. No 2-1 episode is run.
Run: source scripts/env.sh && python tests/test_ddqn_g099_lists.py
"""
import gzip
import tempfile
from pathlib import Path

import scripts.build_diagnostics as bd
import scripts.eval_heldout as eh
import scripts.export_data as ed
from scripts.make_figures import PATHS


def test_export_lists_ddqn_g099() -> None:
    """export() packs runs/ddqn_g099/<seed>/episodes.csv of a finished run (summary.json present)."""
    assert 'ddqn_g099' in ed.EXPERIMENTS
    old = ed.RUNS, ed.DATA, ed.REPO_ROOT
    with tempfile.TemporaryDirectory() as tmp:
        ed.RUNS, ed.DATA, ed.REPO_ROOT = Path(tmp) / 'runs', Path(tmp) / 'results' / 'data', Path(tmp)
        try:
            run = ed.RUNS / 'ddqn_g099' / '0'
            run.mkdir(parents=True)
            (run / 'summary.json').write_text('{}', encoding='utf-8')
            (run / 'episodes.csv').write_text('env_steps,return\n308,917.0\n', encoding='utf-8')
            ed.export()
            out = ed.DATA / 'ddqn_g099' / '0' / 'episodes.csv.gz'
            assert gzip.decompress(out.read_bytes()) == (run / 'episodes.csv').read_bytes()
        finally:
            ed.RUNS, ed.DATA, ed.REPO_ROOT = old
    print('  export_data: ddqn_g099 listed and exported')


def test_eval_heldout_lists_ddqn_g099_final_only() -> None:
    """Preregistration §k: the final checkpoint only, even when step_*.pt files exist next to it."""
    assert eh.CONDITIONS['ddqn_g099'] == ('ddqn_g099', 'final')
    assert ('ddqn_g099', 2) in eh.array_tasks()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / 'ddqn_g099' / '1' / 'checkpoints'
        folder.mkdir(parents=True)
        for name in ('step_0250000.pt', 'step_5000000.pt', 'final.pt'):
            (folder / name).write_bytes(b'')
        assert eh.list_checkpoints(Path(tmp), 'ddqn_g099', 1) == [folder / 'final.pt']
    print('  eval_heldout: ddqn_g099 -> final.pt only')


def test_build_diagnostics_lists_ddqn_g099() -> None:
    """Checkpoint rows and hardware rows include ddqn_g099; the train-log rows stay PQN-only (DDQN has no updates)."""
    assert 'ddqn_g099' in bd.ACT_CONDITIONS
    assert bd.HARDWARE_CONDITIONS == list(PATHS) and 'ddqn_g099' in bd.HARDWARE_CONDITIONS
    assert not [c for c in bd.PQN_CONDITIONS if c.startswith('ddqn')]
    print('  build_diagnostics: ddqn_g099 in checkpoint and hardware lists')


if __name__ == '__main__':
    for test in (test_export_lists_ddqn_g099, test_eval_heldout_lists_ddqn_g099_final_only,
                 test_build_diagnostics_lists_ddqn_g099):
        test()
        print('passed', test.__name__)
    print('DDQN_G099_LISTS_TESTS_OK')

"""submission/pqn_net.py must stay a byte-identical copy of src/pqn_net.py (step 12b).

Why: the grader's verify.py imports our agent.py, which imports pqn_net from the same folder, so submission/
carries its own copy of the network file. If the two copies ever differed, the submitted agent could build a
different network from the one we trained and tested. Comparing bytes (not behaviour) catches any drift,
including a comment change, so the copy is refreshed deliberately or not at all.
Run: source scripts/env.sh && python tests/test_submission_package.py
"""
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL, COPY = ROOT / 'src' / 'pqn_net.py', ROOT / 'submission' / 'pqn_net.py'


def assert_identical(original: Path, copy: Path) -> None:
    assert copy.read_bytes() == original.read_bytes(), (
        f'{copy} differs from {original}: run  cp src/pqn_net.py submission/pqn_net.py')


def test_pqn_net_copy_identical() -> None:
    assert_identical(ORIGINAL, COPY)


def test_drift_is_detected() -> None:
    """The check itself works: a copy with one changed byte is rejected."""
    data = ORIGINAL.read_bytes()
    with tempfile.TemporaryDirectory() as tmp:
        drifted = Path(tmp) / 'pqn_net.py'
        drifted.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        try:
            assert_identical(ORIGINAL, drifted)
        except AssertionError:
            return
    raise AssertionError('a drifted copy was not detected')


if __name__ == '__main__':
    for test in (test_pqn_net_copy_identical, test_drift_is_detected):
        test()
        print('passed', test.__name__)
    print('SUBMISSION_PACKAGE_TESTS_OK')

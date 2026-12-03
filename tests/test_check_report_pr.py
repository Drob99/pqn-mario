"""Checks of scripts/check_report_pr.py on fake commits made from HEAD (step 12e).

Why: tonight's merges rely on this script, so it must pass a harmless PR and fail each kind of unsafe one. The fake
commits are made with git plumbing (a temporary index, hash-object, commit-tree): no branch, no working-tree change,
only unreferenced objects that git gc removes. The LaTeX build is skipped here (--no-build); the full run with the
build is in the step 12e status report.
Run: source scripts/env.sh && python tests/test_check_report_pr.py
"""
import os
import subprocess
import tempfile

from scripts.check_report_pr import REPO, member_of, run_checks

RESULTS = 'report/sections/04_results.tex'


def git(*args: str, env: dict | None = None, stdin: str | None = None) -> str:
    return subprocess.run(['git', *args], cwd=REPO, capture_output=True, text=True, check=True, env=env,
                          input=stdin).stdout.strip()


def fake_commit(path: str, old: str, new: str) -> str:
    """A commit on top of HEAD whose only change is old -> new in path."""
    text = git('show', f'HEAD:{path}')
    assert text.count(old) == 1, old
    blob = git('hash-object', '-w', '--stdin', stdin=text.replace(old, new) + '\n')
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, GIT_INDEX_FILE=f'{tmp}/index')
        git('read-tree', 'HEAD', env=env)
        git('update-index', '--cacheinfo', f'100644,{blob},{path}', env=env)
        tree = git('write-tree', env=env)
    return git('commit-tree', tree, '-p', 'HEAD', '-m', 'fake PR (test_check_report_pr)')


def unique_word() -> str:
    """A word of 6+ letters that occurs exactly once in 04_results at HEAD, so the fake edits below do not depend on
    the section's current prose (members reword it; a fixed phrase broke this test on step 13a's merge results)."""
    text = git('show', f'HEAD:{RESULTS}')
    prose = ' '.join(line.split('%')[0] for line in text.splitlines() if not line.lstrip().startswith(('%', '\\')))
    return next(w for w in prose.split() if w.isalpha() and w.islower() and len(w) >= 6 and text.count(w) == 1)


def verdicts(head: str, member: str) -> dict[str, bool]:
    return {check: ok for check, ok, _ in run_checks(git('rev-parse', 'HEAD'), head, member, do_build=False)}


def test_one_word_change_passes() -> None:
    word = unique_word()
    head = fake_commit(RESULTS, word, word.upper())
    assert verdicts(head, 'Muhammet') == {'(a) files': True, '(b) numbers': True, '(c) words': True,
                                         '(d) lint': True, '(e) pages': True}
    print('  one word changed by its owner: every check passes')


def test_unsafe_changes_fail() -> None:
    word = unique_word()
    head = fake_commit(RESULTS, word, word.upper())
    assert not verdicts(head, 'Abdou')['(a) files']  # Abdou does not own 04_results
    head = fake_commit(RESULTS, '$S = 1.26$', '$S = 1.27$')
    assert not verdicts(head, 'Muhammet')['(b) numbers']  # audit FAIL and "1.26" lost
    head = fake_commit(RESULTS, word, word + ' very' * 30)
    assert not verdicts(head, 'Muhammet')['(c) words']
    print('  other member\'s file, changed number, over the word cap: each fails its check')


def test_login_mapping() -> None:
    assert member_of('ans-rehman', 'ans-rehman') == 'Ans'
    assert member_of('Selimks-sn', 'Salim Ksous') == 'Selim'
    assert member_of('MuhammetAnnayev', 'Muhammet Annayev') == 'Muhammet'
    assert member_of('AbdouBRGit', 'Abdou Ben Romdhane') == 'Abdou'
    assert member_of('Drob99', 'Omar Bahaeldin Abdalla') == 'Omar'
    print('  logins map to members')


if __name__ == '__main__':
    for test in (test_login_mapping, test_one_word_change_passes, test_unsafe_changes_fail):
        test()
        print('passed', test.__name__)
    print('CHECK_REPORT_PR_TESTS_OK')

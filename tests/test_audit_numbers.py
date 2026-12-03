"""Checks of scripts/audit_numbers.py on a tiny hand-made report (step 12e).

Why: the audit is what lets us say on Friday that every number in the PDF is the frozen value. It must pass a correct
number, fail a wrong one and fail a number without a source, and it must read the number formats the report uses.
Run: source scripts/env.sh && python tests/test_audit_numbers.py
"""
import tempfile
from pathlib import Path

from scripts.audit_numbers import Files, agrees, audit, numbers_in

MAIN = '\\documentclass{article}\n\\begin{document}\n\\input{sections/a}\n\\end{document}\n'
SECTION = '\n'.join([
    'PQN reached $S = 1.26$ (1.24--1.28). % src: data/c.csv name=pqn S_mean S_min S_max',   # correct
    'DDQN reached $S = 0.85$. % src: data/c.csv name=ddqn S_mean',                          # wrong: 0.8046
    'The run took 1.45 hours.',                                                             # no source
    'It ran 7.6 times faster. % src: = one[data/c.csv name=pqn speed] / one[data/c.csv name=ddqn speed]',
    'On stage 2-1, see \\cref{fig:x}a and Sec.~5.5 of \\textcite{paper}, with 3 seeds.',     # exempt only
])
CSV = 'name,S_mean,S_min,S_max,speed\npqn,1.264576,1.240444,1.282636,963.4\nddqn,0.8046,0.7756,0.8367,126.8\n'


def test_number_formats() -> None:
    texts = [n[0] for n in numbers_in('5M steps, 1{,}405 and 65\\%, $1/15$, $2.5 \\times 10^{-4}$, 0.70--0.79')]
    assert texts == ['5M', '1,405', '65\\%', '1/15', '2.5 \\times 10^{-4}', '0.70', '0.79'], texts
    five_m, = numbers_in('5M')
    assert agrees(five_m, 5000192) and not agrees(five_m, 5600000)
    pct, = numbers_in('65\\%')
    assert agrees(pct, 0.650991) and not agrees(pct, 0.6449)
    assert numbers_in('stage 2-1 (\\cref{sec:a}, Thm.~2, $\\ell_2$, 3 seeds, last 500k steps)') == []
    print('  number formats: 5M, 1,405, 65%, 1/15, 2.5e-4, ranges; exempt: stages, refs, locators, subscripts')


def test_correct_wrong_and_unsourced() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / 'report' / 'sections').mkdir(parents=True)
        (root / 'report' / 'tables').mkdir()
        (root / 'data').mkdir()
        (root / 'report' / 'main.tex').write_text(MAIN, encoding='utf-8')
        (root / 'report' / 'sections' / 'a.tex').write_text(SECTION, encoding='utf-8')
        (root / 'data' / 'c.csv').write_text(CSV, encoding='utf-8')
        rows, _ = audit(Files(root, None))
    by_line = {}
    for _, line, number, source, _, status in rows:
        by_line.setdefault(line, []).append((number, status, source))
    assert [s for _, s, _ in by_line[1]] == ['OK', 'OK', 'OK'], by_line[1]
    assert by_line[2] == [('0.85', 'FAIL', 'no cited value agrees')], by_line[2]
    assert by_line[3] == [('1.45', 'FAIL', '(no % src)')], by_line[3]
    assert by_line[4][0][:2] == ('7.6', 'OK'), by_line[4]
    assert 5 not in by_line
    print('  correct number OK, wrong number FAIL, number without a source FAIL, ratio OK, exempt line skipped')


if __name__ == '__main__':
    for test in (test_number_formats, test_correct_wrong_and_unsourced):
        test()
        print('passed', test.__name__)
    print('AUDIT_NUMBERS_TESTS_OK')

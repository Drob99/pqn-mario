"""Checks of scripts/lint_report.py on hand-made .tex lines (step 12d).

Why: the lint is the last gate before the report is frozen, so it must catch each kind of problem it claims to
catch, and must not flag what the report legitimately contains (stage names, comments, display math, captions).
Run: source scripts/env.sh && python tests/test_lint_report.py
"""
import tempfile
from pathlib import Path

from scripts.lint_report import lint_lines, prose_words, section_pages


def kinds(lines: list[str], is_table: bool = False) -> list[str]:
    return [what for _, _, what, _ in lint_lines('t.tex', lines, is_table)]


def test_catches_each_problem() -> None:
    assert any('internal token' in k for k in kinds(['The arm pqn\\_noln was slower.']))
    assert any('internal token' in k for k in kinds(['See commit 83384c9 for the data.']))
    assert kinds(['We normalise the input.']) == ['British spelling']
    assert kinds(["The rule doesn't hold."]) == ['contraction']
    assert kinds(['PQN reached 1.26 stages.']) == ['digits without % src']
    long = ' '.join(['word'] * 31) + '.'
    assert kinds([long]) == ['sentence of 31 words']
    print('  catches tokens, hashes, British spelling, contractions, untraced digits, long sentences')


def test_allows_legitimate_text() -> None:
    assert kinds(['PQN reached 1.26 stages. % src: results/analysis/criteria.csv']) == []
    assert kinds(['% a comment with pqn_noln and 83384c9']) == []
    assert kinds(['No agent cleared stage 2-1 or left 1-1 badly.']) == []
    assert kinds(['\\begin{equation}', '  G_t = r_t + 0.99 x_{t+1}', '\\end{equation}']) == []
    assert kinds(['  \\caption{Results at 5M steps.}\\label{fig:x}']) == []
    assert kinds(['As \\cref{tab:criteria} and \\textcite{gallici2025pqn} show, analysis helps.']) == []
    assert kinds(['PQN & 1.26 & 0.80 \\\\'], is_table=True) == []
    print('  allows src-commented numbers, comments, stage names, display math, captions, refs, table numbers')


def test_page_and_word_measures() -> None:
    # text block top at 100 sp, height 1000 sp: a mark at y = 600 on page 2 sits 0.5 of the way down -> 1.5 pages
    aux = '\\posmarkentry{01_summary}{1}{900}{100}{1000}\n\\posmarkentry{end}{2}{-400}{100}{1000}\n'
    aux = aux.replace('{100}', '{1100}')
    pos = section_pages(aux)
    assert list(pos) == ['01_summary', 'end'] and abs(pos['01_summary'] - 0.2) < 1e-9 and abs(pos['end'] - 2.5) < 1e-9
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / 's.tex'
        f.write_text('% comment words here\nWe ran 3 seeds. % src: x\n\\begin{figure}\nignored words\n\\end{figure}\n'
                     'As \\cref{fig:a} shows, $S = 1$ rose.\n', encoding='utf-8')
        assert prose_words(f) == 4 + 4, prose_words(f)  # "We ran 3 seeds." + "As shows, x rose."
    print('  page positions from \\posmark entries; prose words skip comments, floats and references')


if __name__ == '__main__':
    for test in (test_catches_each_problem, test_allows_legitimate_text, test_page_and_word_measures):
        test()
        print('passed', test.__name__)
    print('LINT_REPORT_TESTS_OK')

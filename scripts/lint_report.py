"""Lint the report: the .tex prose and the compiled PDF's text (step 12c rules, committed in step 12d).

Why: the PDF must contain no internal IDs (condition ids, file paths, hashes, step numbers), only American spelling,
no contractions, sentences of at most 30 words, and a "% src" comment on every prose line with a number, so each
number can be traced to a file at the data freeze. Checking this by eye before Friday's freeze is unreliable.

Prose = .tex text outside comments, outside display math (equation, tabular are checked for tokens only), with
inline math replaced by MATH and LaTeX commands with their reference/citation arguments removed. One sentence per
source line is the report's convention, so the "% src" check is per line. Exempt from the digit check: stage names
(1-1, 2-1), captions (their numbers are in the text), and lengths such as {-4ex}.

It also prints, per section file, the prose word count and the pages it occupies (from the \\posmark positions that
main.tex writes to the .aux file), and flags a body longer than MAX_PAGES before the references.

Run (after `cd report && latexmk`): python scripts/lint_report.py [report dir]   -> prints problems, exit 1 if any
"""
import re
import subprocess
import sys
from pathlib import Path

TOKENS = [r'\b\d{2}[a-z]\b', r'\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{7,}\b', r'_', r'pqn_', r'ddqn_', r'var_',
          r'cand5m', r'PROJECT_LOG', r'(?i)\battempt', r'(?i)\bofficial', r'TODO', r'\bD\d+\b', r'§', r'(?i)prereg',
          r'(?i)placeholder', r'(?i)pending', r'\.py\b', r'\.csv\b', r'(?i)\bstep ?\d', r'g099', r'ln_dense']
BRITISH = r'(?i)normalis|behaviour|colour|analys(e|ed|es|ing)\b|modell|stabilis|optimis|favour|centre'
CONTRACTION = r"(?i)n't\b|'re\b|'ve\b|'ll\b|'d\b|\bit's\b|\bthat's\b|\bthere's\b|\blet's\b"
PDF_TOKENS = r'(?i)pqn_|ddqn_|var_|cand5m|PROJECT_LOG|attempt|official|TODO|prereg|pending|placeholder|\.py\b|\.csv\b|§|g099'
MAX_WORDS = 30
MAX_PAGES = 8.0     # course limit before the references
REF_COMMANDS = r'\\(c?ref|Cref|label|posmark|cite|parencites?|textcite|citeyear|url|includegraphics|input|begin|end)'


def prose_of(code: str) -> str:
    """One line of .tex (comment already removed) -> its prose: inline math -> MATH, commands and ref args removed."""
    text = re.sub(r'\$[^$]*\$', ' MATH ', code)
    text = re.sub(REF_COMMANDS + r'(\[[^\]]*\])*\{[^}]*\}(\{[^}]*\})?', ' ', text)
    return re.sub(r'\\[a-zA-Z]+\*?', ' ', text)


def lint_lines(name: str, lines: list[str], is_table: bool = False) -> list[tuple]:
    """Problems as (file, line, what, excerpt). Lines before \\begin{document} in main.tex are skipped by the caller."""
    problems, display = [], 0
    for n, raw in enumerate(lines, 1):
        code = re.sub(r'(?<!\\)%.*', '', raw)
        display += len(re.findall(r'\\begin\{(equation|tabular)\}', code))
        in_display = display > 0
        display -= len(re.findall(r'\\end\{(equation|tabular)\}', code))
        if in_display and not is_table:
            continue  # display math: no prose to check
        prose = re.sub(r'\b\d-\d\b', ' STAGE ', prose_of(code))  # stage names are names, not numbers
        prose = re.sub(r'\{-?\d+(\.\d+)?(ex|em|pt|cm)\}', ' ', prose)
        if not prose.strip():
            continue
        excerpt = prose.strip()[:90]
        problems += [(name, n, f'internal token /{p}/', excerpt) for p in TOKENS if re.search(p, prose)]
        if re.search(BRITISH, prose):
            problems.append((name, n, 'British spelling', excerpt))
        if re.search(CONTRACTION, prose):
            problems.append((name, n, 'contraction', excerpt))
        if is_table:
            continue
        for sentence in re.split(r'(?<=[.?!])\s+(?=[A-Z\\(])', prose):
            words = len(re.findall(r"[A-Za-z0-9][\w'.,-]*", sentence))
            if words > MAX_WORDS:
                problems.append((name, n, f'sentence of {words} words', sentence.strip()[:90]))
        has_digit = re.search(r'\d', prose.replace('MATH', '')) or re.search(r'\$[^$]*\d', re.sub(r'\b\d-\d\b', '', code))
        if has_digit and '% src' not in raw and '\\caption' not in raw:
            problems.append((name, n, 'digits without % src', excerpt))
    return problems


def lint_tex(report: Path) -> list[tuple]:
    problems = []
    main = (report / 'main.tex').read_text(encoding='utf-8').splitlines()
    start = next(i for i, l in enumerate(main) if '\\begin{document}' in l)
    problems += [(f, n + start, w, e) for f, n, w, e in lint_lines('main.tex', main[start:])]
    for f in sorted((report / 'sections').glob('*.tex')):
        problems += lint_lines(f.name, f.read_text(encoding='utf-8').splitlines())
    for f in sorted((report / 'tables').glob('*.tex')):
        problems += lint_lines(f.name, f.read_text(encoding='utf-8').splitlines(), is_table=True)
    return problems


def lint_build(report: Path) -> list[tuple]:
    """Undefined references/citations and overfull boxes (LaTeX log), biber warnings, internal tokens in the PDF."""
    log = (report / 'build' / 'main.log').read_text(encoding='latin-1')
    blg = (report / 'build' / 'main.blg').read_text(encoding='latin-1')
    problems = [('main.log', 0, m.group(0).strip(), '') for m in re.finditer(r'.*(undefined|Overfull).*', log)]
    problems += [('main.blg', 0, m.group(0).strip(), '') for m in re.finditer(r'.*(WARN|ERROR).*', blg)]
    pdf_text = subprocess.run(['gs', '-q', '-dNOPAUSE', '-dBATCH', '-sDEVICE=txtwrite', '-sOutputFile=-',
                               str(report / 'build' / 'main.pdf')], capture_output=True, check=True).stdout
    for m in re.finditer(PDF_TOKENS, pdf_text.decode('latin-1')):
        problems.append(('main.pdf', 0, f'internal token in PDF text: {m.group(0)}', ''))
    return problems


def prose_words(path: Path) -> int:
    """Words of prose in one section file: no comments, floats (figure, table), equations or claimbox titles."""
    words, skip = 0, 0
    for raw in path.read_text(encoding='utf-8').splitlines():
        code = re.sub(r'(?<!\\)%.*', '', raw)
        skip += len(re.findall(r'\\begin\{(figure|table|equation)\}', code))
        if not skip:
            words += len(re.findall(r"[A-Za-z0-9][\w'.,-]*", prose_of(code).replace('MATH', 'x')))
        skip -= len(re.findall(r'\\end\{(figure|table|equation)\}', code))
    return words


def section_pages(aux_text: str) -> dict[str, float]:
    """\\posmarkentry{key}{page}{y}{top}{height} lines -> {key: position in pages from the start of page 1}, in order."""
    marks = re.findall(r'\\posmarkentry\{([\w]+)\}\{(\d+)\}\{(-?\d+)\}\{(\d+)\}\{(\d+)\}', aux_text)
    return {k: int(page) - 1 + (int(top) - int(y)) / int(h) for k, page, y, top, h in marks}


def page_table(report: Path) -> tuple[list[str], list[tuple]]:
    """Lines 'file words pages' per section file, and a problem if the body exceeds MAX_PAGES."""
    pos = section_pages((report / 'build' / 'main.aux').read_text(encoding='latin-1'))
    keys = list(pos)
    lines = [f'{"section file":<22}{"words":>7}{"pages":>7}', f'{"title + abstract":<22}{"":>7}{pos[keys[0]]:>7.2f}']
    for k, nxt in zip(keys, keys[1:]):  # a section's share = from its mark to the next mark, floats included
        lines.append(f'{k:<22}{prose_words(report / "sections" / f"{k}.tex"):>7}{pos[nxt] - pos[k]:>7.2f}')
    lines.append(f'{"body before references":<22}{"":>7}{pos["end"]:>7.2f}')
    too_long = [('main.pdf', 0, f'body is {pos["end"]:.2f} pages (> {MAX_PAGES})', '')] if pos['end'] > MAX_PAGES else []
    return lines, too_long


def main() -> None:
    report = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / 'report'
    tex, build = lint_tex(report), lint_build(report)
    table, too_long = page_table(report)
    build += too_long
    print(*table, sep='\n')
    for p in tex + build:
        print(*p, sep=' | ')
    print(f'LINT: {len(tex)} .tex problem(s), {len(build)} build/PDF problem(s)')
    sys.exit(1 if tex or build else 0)


if __name__ == '__main__':
    main()

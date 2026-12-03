"""Check every number in the report against the file its "% src:" comment cites (step 12e).

Why: Friday's audit has to show that each number in the PDF is the value in the frozen data, rounded as the text
rounds it. By hand that is about 200 numbers; a member's edit tonight can silently change one. This script reads the
cited value from the file at a git commit (default HEAD) and compares.

A report line is one sentence (the report's convention), or one table row. Its comment has this form:
    <prose> % src: ITEM; ITEM; ...
An ITEM is one of:
    PATH [FILTER ...] FIELD [FIELD ...]      csv / csv.gz: the rows that pass every FILTER, key=value (* globs
                                             allowed) or key>max-N (rows within N of the column's maximum, e.g.
                                             env_steps>max-500000 = the last 500k steps); or json (FIELD = dotted
                                             key). PATH may contain * globs (a * does not cross a /).
                                             Several rows or files give each value plus their mean, min, max, std
                                             (ddof = 1), sum and count.
    PATH /REGEX/                             any text file: every number in the regex's groups (or its whole match)
    = EXPR                                   arithmetic (+ - * /) on numbers and AGG[ITEM] terms, AGG one of
                                             mean, min, max, std, sum, count, one (exactly one value)
    given NUMBERS (reason)                   a number stated by a source no script can read (the paper, a design
                                             choice); listed as GIVEN so a person checks it
    anything else                            a note: printed, but it supplies no value
A trailing "(...)" on a PATH item is a note. A number in the line passes if it agrees, after the rounding used in
the text, with any value its items supply ("1.26" agrees with 1.264576; "5M" with 5000192; "65%" with 0.650991).

Run: python scripts/audit_numbers.py [--worktree] [--rev REV] [--root DIR]  -> table, exit 1 on any FAIL
"""
import argparse
import ast
import csv
import fnmatch
import gzip
import io
import json
import operator
import re
import statistics
import subprocess
import sys
from pathlib import Path

# Numbers the audit skips: (rule, regex on the line without its comment). Printed with every run.
EXEMPT = [
    ('stage names such as 1-1, 2-1', r'\b\d-\d\b'),
    ('references, citations, URLs and their notes', r'\\(c?ref|Cref|label|posmark|cite|parencites?|textcite|citeyear'
                                                    r'|url|includegraphics|input)(\[[^\]]*\])*\{[^}]*\}(\{[^}]*\})?'),
    ('locators (Sec., Eq., Thm., Lemma, Fig., Table, Ch., App., Alg., Assumption, Variation + number)',
     r'(Sec|Eqs?|Thm|Theorem|Lemma|Fig|Figure|Table|Ch|App|Alg|Assumption|Variation)\.?~?\s*\d+(\.\d+)*[a-z]?'),
    ('LaTeX lengths and column counts', r'\{-?\d+(\.\d+)?(ex|em|pt|cm)\}|\\multicolumn\{\d+\}'),
    ('notation subscripts and superscripts (\\ell_2, r_t, G^\\lambda_t)', r'_(\{[^}]*\}|\\?\w)|(?<!10)\^(\{[^}]*\}|\\?\w)'),
    ('design constants: "3 seeds", "3 seed pairs", the "last 500k" metric window', r'\b3 seeds?( pairs)?\b|last 500k'),
    ('row numbers of the claims table ("1." at the start of a line)', r'^\d\.\s'),
]
MAX_SINGLE = 10  # a selection of more rows than this supplies only its aggregates
AGGREGATE_LABEL = re.compile(r'(mean|min|max|std|sum|count) of \d+ ')
SRC = re.compile(r'(?<!\\)%\s*src:(.*)$')
NUMBER = re.compile(r'(?<![\w.])([+-]?)(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?'
                    r'(\s*\\times\s*10\^\{?(-?\d+)\}?)?(\s*\\%|\s*%|[kM]\b)?')
AGGREGATES = {'mean': statistics.mean, 'min': min, 'max': max, 'sum': sum, 'count': len,
              'std': lambda v: statistics.stdev(v) if len(v) > 1 else 0.0}


class Files:
    """Reads repository files at a git revision (rev) or, with rev=None, from the working tree."""

    def __init__(self, root: Path, rev: str | None):
        self.root, self.rev = root, rev
        listing = subprocess.run(['git', 'ls-tree', '-r', '--name-only', rev], cwd=root, capture_output=True,
                                 text=True, check=True).stdout.split() if rev else None
        self.names, self.cache = listing, {}

    def read(self, path: str) -> bytes:
        if path not in self.cache:  # criteria.csv is cited ~60 times
            self.cache[path] = (self.root / path).read_bytes() if self.rev is None else subprocess.run(
                ['git', 'show', f'{self.rev}:{path}'], cwd=self.root, capture_output=True, check=True).stdout
        return self.cache[path]

    def glob(self, pattern: str) -> list[str]:
        if self.rev is None:
            return sorted(str(p.relative_to(self.root)) for p in self.root.glob(pattern) if p.is_file())
        return sorted(n for n in self.names if fnmatch.fnmatchcase(n, pattern) and
                      n.count('/') == pattern.count('/'))


def numbers_in(code: str) -> list[tuple[str, float, float, bool]]:
    """Numbers in one line without its comment, after the exemptions: (text, value, tolerance, is_percent)."""
    for _, rule in EXEMPT:
        code = re.sub(rule, ' ', code)
    code = code.replace('{,}', ',').replace('--', ' to ')
    found = []
    for i, part in enumerate(code.split('$')):
        if i % 2:  # inline math: a/b is one number (the reward scale 1/15)
            for m in re.finditer(r'(?<![\w.])(\d+)/(\d+)\b', part):
                found.append((m.group(0), int(m.group(1)) / int(m.group(2)), 1e-9, False))
            part = re.sub(r'(?<![\w.])\d+/\d+\b', ' ', part)
        for m in NUMBER.finditer(part):
            sign, whole, frac, sci, exp, suffix = m.groups()
            value = float(sign + whole.replace(',', '') + (frac or ''))
            unit = {'k': 1e3, 'M': 1e6}.get((suffix or '').strip(), 1.0) * (10.0 ** int(exp) if sci else 1.0)
            tolerance = 0.5 * 10.0 ** -(len(frac) - 1 if frac else 0) * unit
            found.append((m.group(0).strip(), value * unit, tolerance, '%' in (suffix or '')))
    return found


def agrees(number: tuple, value: float) -> bool:
    _, shown, tolerance, is_percent = number
    candidates = [value, value * 100] if is_percent else [value]
    return any(abs(c - shown) <= tolerance * (1 + 1e-9) + 1e-12 for c in candidates)


def closeness(number: tuple, value: float) -> float:
    _, shown, _, is_percent = number
    return min(abs(c - shown) for c in ([value, value * 100] if is_percent else [value]))


def with_aggregates(values: list[tuple[float, str]], what: str) -> list[tuple[float, str]]:
    """Several values (seeds, rows, files) -> the values plus their mean, min, max, std, sum and count. Single rows
    of a long selection (> MAX_SINGLE, e.g. the episodes of a run) are marked '~': they feed AGG[...] terms, but no
    sentence number is matched against one of them."""
    if len(values) < 2:
        return values
    numbers = [v for v, _ in values]
    return (values if len(values) <= MAX_SINGLE else [(v, '~' + label) for v, label in values]) + [(f(numbers), f'{name} of {len(numbers)} {what}') for name, f in AGGREGATES.items()]


def as_number(text) -> float | None:
    if isinstance(text, bool) or text in ('', None, 'True', 'False'):
        return None
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def table_values(files: Files, path: str, filters: list[str], fields: list[str]) -> list[tuple[float, str]]:
    """csv rows matching every key=value filter -> the numeric fields (each row, then aggregates per field)."""
    out = []
    for name in files.glob(path):
        raw = files.read(name)
        rows = list(csv.DictReader(io.StringIO((gzip.decompress(raw) if name.endswith('.gz') else raw).decode())))
        for f in filters:  # key=glob, or key>max-N: the rows within N of the column's maximum (the last 500k)
            key, op, want = re.fullmatch(r'(\w+)(=|>max-)(.*)', f).groups()
            if rows and key not in rows[0]:
                raise ValueError(f'{name} has no column {key}')
            if op == '=':
                rows = [r for r in rows if fnmatch.fnmatchcase(r[key], want)]
            else:
                top = max(float(r[key]) for r in rows)
                rows = [r for r in rows if float(r[key]) > top - float(want)]
        if not rows:
            raise ValueError(f'{name}: no row matches {" ".join(filters)}')
        for field in fields:
            if field not in rows[0]:
                raise ValueError(f'{name} has no column {field}')
            values = [(as_number(r[field]), f'{field}') for r in rows]
            out += with_aggregates([(v, label) for v, label in values if v is not None], f'{field} rows')
    return out


def json_values(files: Files, path: str, fields: list[str]) -> list[tuple[float, str]]:
    """One dotted key per FIELD, from every json file the PATH glob matches (aggregated over files)."""
    names, out = files.glob(path), []
    if not names:
        raise ValueError(f'no file matches {path}')
    for field in fields:
        values = []
        for name in names:
            node = json.loads(files.read(name))
            for key in field.split('.'):
                if not isinstance(node, dict) or key not in node:
                    raise ValueError(f'{name} has no key {field}')
                node = node[key]
            if as_number(node) is not None:
                values.append((float(node), field))
        out += with_aggregates(values, f'{field} files')
    return out


def regex_values(files: Files, path: str, pattern: str) -> list[tuple[float, str]]:
    names, out = files.glob(path), []
    if not names:
        raise ValueError(f'no file matches {path}')
    for name in names:
        for m in re.finditer(pattern, files.read(name).decode('utf-8', 'replace'), re.MULTILINE):
            for text in (m.groups() or (m.group(0),)):
                out += [(float(x), f'/{pattern}/') for x in re.findall(r'-?\d+(?:\.\d+)?', (text or '').replace('_', ''))]
    if not out:
        raise ValueError(f'/{pattern}/ matches no number in {path}')
    return out


def expr_value(files: Files, expr: str) -> list[tuple[float, str]]:
    """'= mean[ITEM] / 3600' -> one value. Only + - * / on numbers and AGG[ITEM] terms."""
    terms = {}

    def term(m: re.Match) -> str:
        values = [v for v, label in item_values(files, m.group(2)) if not AGGREGATE_LABEL.match(label)]
        if m.group(1) == 'one' and len(values) != 1:
            raise ValueError(f'one[{m.group(2)}] gives {len(values)} values')
        terms[f't{len(terms)}'] = values[0] if m.group(1) == 'one' else AGGREGATES[m.group(1)](values)
        return f' t{len(terms) - 1} '

    text = re.sub(r'\b(mean|min|max|std|sum|count|one)\[([^\]]*)\]', term, expr)
    text = re.sub(r'\s*\((?![^()]*\bt\d)[^()]*\)\s*$', '', text)  # a trailing "(note)" with no term in it
    tree = ast.parse(text.strip(), mode='eval')
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}

    def ev(node) -> float:
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -ev(node.operand)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name) and node.id in terms:
            return terms[node.id]
        raise ValueError(f'cannot evaluate {expr}')
    return [(ev(tree.body), f'= {expr.strip()}')]


def item_values(files: Files, item: str) -> list[tuple[float, str]]:
    """One ITEM of a src comment -> its (value, label) list. Raises ValueError if a cited file or field is wrong."""
    item = item.strip()
    if item.startswith('='):
        return expr_value(files, item[1:])
    if item.startswith('given '):
        reason = re.search(r'\((.*)\)\s*$', item)
        numbers = re.sub(r'\(.*\)\s*$', '', item[6:])
        return [(float(x), f'GIVEN: {reason.group(1) if reason else "no reason"}')
                for x in re.findall(r'-?\d+(?:\.\d+)?(?:e-?\d+)?', numbers)]
    regex = re.fullmatch(r'(\S+)\s+/(.*)/', item)
    if regex:
        return regex_values(files, regex.group(1), regex.group(2))
    tokens = re.sub(r'\s+\([^()]*\)\s*$', '', item).replace(',', ' ').split()
    if not tokens or not re.fullmatch(r'[\w./*-]+\.(csv|csv\.gz|json)', tokens[0]):
        return []  # a note
    filters = [t for t in tokens[1:] if re.fullmatch(r'\w+(=|>max-).*', t)]
    path, fields = tokens[0], [t for t in tokens[1:] if t not in filters]
    if path.endswith('.json'):
        return json_values(files, path, fields)
    return table_values(files, path, filters, fields)


def report_lines(files: Files) -> list[tuple[str, int, str]]:
    """(file, line number, raw line) of main.tex after \\begin{document}, sections/*.tex and tables/*.tex, minus
    comment-only lines and display equations."""
    out = []
    names = ['report/main.tex'] + files.glob('report/sections/*.tex') + files.glob('report/tables/*.tex')
    for name in names:
        lines, started, display = files.read(name).decode().splitlines(), not name.endswith('main.tex'), 0
        for n, raw in enumerate(lines, 1):
            started = started or '\\begin{document}' in raw
            code = re.sub(r'(?<!\\)%.*', '', raw)
            display += code.count('\\begin{equation}') - code.count('\\end{equation}')
            if started and not display and '\\end{equation}' not in code and code.strip():
                out.append((name, n, raw))
    return out


def audit(files: Files) -> tuple[list[tuple], list[str]]:
    """-> rows (file, line, number, source, value, status) and notes (cited text that supplies no value)."""
    rows, notes = [], []
    for name, n, raw in report_lines(files):
        numbers = numbers_in(re.sub(r'(?<!\\)%.*', '', raw))
        src = SRC.search(raw)
        if not numbers:
            continue
        if not src:
            rows += [(name, n, num[0], '(no % src)', '', 'FAIL') for num in numbers]
            continue
        values = []
        for item in src.group(1).split(';'):
            try:
                found = item_values(files, item)
            except (ValueError, KeyError, subprocess.CalledProcessError, SyntaxError) as e:
                rows.append((name, n, '', f'cannot resolve ({e}): {item.strip()}', '', 'FAIL'))
                continue
            values += found
            if not found:
                notes.append(f'{name}:{n}: {item.strip()}')
        for num in numbers:
            # the closest agreeing value ("0" is lambda = 0, not a diff of -0.397); on a tie, data before GIVEN
            ranked = sorted((vl for vl in values if not vl[1].startswith('~')),
                            key=lambda vl: (closeness(num, vl[0]), vl[1].startswith('GIVEN')))
            match = next(((v, label) for v, label in ranked if agrees(num, v)), None)
            if match is None:
                rows.append((name, n, num[0], 'no cited value agrees', '', 'FAIL'))
            else:
                status = 'GIVEN' if match[1].startswith('GIVEN') else 'OK'
                rows.append((name, n, num[0], match[1], f'{match[0]:.6g}', status))
    return rows, notes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--rev', default='HEAD', help='git revision or tree to read (default HEAD)')
    parser.add_argument('--worktree', action='store_true', help='read the working tree instead of a revision')
    parser.add_argument('--quiet', action='store_true', help='print only failures and the summary')
    args = parser.parse_args()
    rows, notes = audit(Files(args.root, None if args.worktree else args.rev))
    print('Exempt (not audited):', *[f'  - {rule}' for rule, _ in EXEMPT], sep='\n')
    print(f'{"file":<36}{"line":>5}  {"number":<12}{"value":<12}{"status":<7}source')
    for name, n, num, source, value, status in rows:
        if status == 'FAIL' or not args.quiet:
            print(f'{name.removeprefix("report/"):<36}{n:>5}  {num:<12}{value[:11]:<12}{status:<7}{source[:90]}')
    print(f'Notes (cited, supply no value): {len(notes)}', *[f'  {x}' for x in notes] if not args.quiet else [],
          sep='\n')
    counts = {s: sum(r[5] == s for r in rows) for s in ('OK', 'GIVEN', 'FAIL')}
    print(f'AUDIT: {counts["OK"]} OK, {counts["GIVEN"]} GIVEN (check by hand), {counts["FAIL"]} FAIL')
    sys.exit(1 if counts['FAIL'] else 0)


if __name__ == '__main__':
    main()

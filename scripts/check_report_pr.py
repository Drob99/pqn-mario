"""Decide whether a member's report PR is safe to merge (step 12e). Prints one PASS/FAIL line per check; merges nothing.

Why: tonight each member revises their own section in a PR. Before merging, we need to know that the PR touched only
its author's files, changed no number, kept the section within its word cap, and still lints and builds to at most
8 pages. All checks run on the merge result (main + the PR, as `git merge-tree` writes it), not on the PR head,
because that is what main will contain.

  (a) files    every changed file is one of the author's own section files (OWNERS; Omar owns all others)
  (b) numbers  audit_numbers.py passes on the merge result, and every number each changed .tex file had on main
               still appears in it (same text, same count)
  (c) words    prose words of each changed section <= its cap (WORD_CAPS, the step 12d draft's counts)
  (d) lint     lint_report.py: no .tex problem and no build/PDF problem
  (e) pages    body before the references <= 8 pages (from the \\posmark positions)

Run (inside an allocation: it builds the report):
  python scripts/check_report_pr.py 21                        a GitHub PR (author from GitHub, logins mapped below)
  python scripts/check_report_pr.py --head BRANCH --author Ans  a local branch or commit, as if Ans opened it
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import audit_numbers, lint_report  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
TEXLIVE = '/sw/rl9c/texlive/2022/rl9_binary/install-tl-20221109/bin/x86_64-linux'
SECTIONS = 'report/sections/{}.tex'
OWNERS = {
    'Muhammet': [SECTIONS.format('04_results')],
    'Abdou': [SECTIONS.format(s) for s in ('05_ablation', '07a_lambda')],
    'Selim': [SECTIONS.format(s) for s in ('02_why_mario', '07_variations', '07b_lnplacement', '09_limitations')],
    'Ans': [SECTIONS.format(s) for s in ('06_claims', '07c_epochs')] + ['report/tables/claims.tex'],
}
# The caps guard member revisions; the binding limit is 8 pages. Three caps are the integrated counts, which
# include the paper-wording fixes in Sec. 4, 5 and 7.2.
WORD_CAPS = {'04_results': 398, '05_ablation': 276, '07a_lambda': 207, '02_why_mario': 155, '07_variations': 44,
             '07b_lnplacement': 350, '09_limitations': 169, '06_claims': 316, '07c_epochs': 156}
NAME_KEYS = {'Muhammet': ('muhammet',), 'Abdou': ('abdou',), 'Selim': ('selim', 'salim'), 'Ans': ('ans',),
             'Omar': ('omar', 'drob99')}


def git(*args: str) -> str:
    return subprocess.run(['git', *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def login_to_name() -> dict[str, str]:
    """GitHub login -> commit author name, from the repository's commit history on GitHub."""
    lines = subprocess.run(['gh', 'api', 'repos/{owner}/{repo}/commits?per_page=100', '--paginate', '--jq',
                            '.[] | select(.author != null) | "\\(.author.login)|\\(.commit.author.name)"'],
                           cwd=REPO, capture_output=True, text=True, check=True).stdout.split('\n')
    return dict(line.split('|', 1) for line in sorted(set(lines)) if '|' in line)


def member_of(login: str, name: str) -> str | None:
    words = f'{login} {name}'.lower().replace('-', ' ').split()
    hits = [m for m, keys in NAME_KEYS.items() if any(k in words or any(w.startswith(k) for w in words)
                                                       for k in keys)]
    return hits[0] if len(hits) == 1 else None


def allowed(member: str, path: str) -> bool:
    if member == 'Omar':
        return not any(path in files for files in OWNERS.values())
    return path in OWNERS.get(member, [])


def tex_numbers(rev: str, path: str) -> Counter:
    """Multiset of the number texts in one .tex file at a revision (empty if the file does not exist there)."""
    try:
        text = git('show', f'{rev}:{path}')
    except subprocess.CalledProcessError:
        return Counter()
    lines = [re.sub(r'(?<!\\)%.*', '', line) for line in text.splitlines()]
    return Counter(num[0] for line in lines for num in audit_numbers.numbers_in(line))


def build(report: Path) -> bool:
    env = dict(os.environ, PATH=f'{TEXLIVE}:{os.environ["PATH"]}')
    return subprocess.run(['latexmk'], cwd=report, env=env, capture_output=True).returncode == 0


def run_checks(base: str, head: str, member: str, do_build: bool = True) -> list[tuple[str, bool, list[str]]]:
    """(check, passed, detail lines) for checks (a)-(e) on the merge of head into base."""
    merged = subprocess.run(['git', 'merge-tree', '--write-tree', base, head], cwd=REPO, capture_output=True, text=True)
    if merged.returncode != 0:
        return [('merge', False, ['the PR does not merge cleanly into main: ' + merged.stdout.splitlines()[-1]])]
    tree = merged.stdout.split()[0]
    changed = git('diff', '--name-only', base, tree).split()
    results = []

    foreign = [p for p in changed if not allowed(member, p)]
    results.append(('(a) files', not foreign, [f'changed: {", ".join(changed) or "nothing"}'] +
                    [f'not {member}\'s file: {p}' for p in foreign]))

    rows, _ = audit_numbers.audit(audit_numbers.Files(REPO, tree))
    fails = [f'audit FAIL {r[0]}:{r[1]} {r[2]} {r[3][:80]}' for r in rows if r[5] == 'FAIL']
    for path in (p for p in changed if p.endswith('.tex')):
        lost = tex_numbers(base, path) - tex_numbers(tree, path)
        fails += [f'{path}: "{num}" was on main {count} more time(s)' for num, count in lost.items()]
    results.append(('(b) numbers', not fails, fails or [f'{len(rows)} numbers audited on the merge result']))

    with tempfile.TemporaryDirectory() as tmp:
        archive = subprocess.run(['git', 'archive', tree, 'report'], cwd=REPO, capture_output=True, check=True).stdout
        subprocess.run(['tar', '-x', '-C', tmp], input=archive, check=True)
        report = Path(tmp) / 'report'
        words = []
        for name, cap in WORD_CAPS.items():
            if SECTIONS.format(name) in changed:
                n = lint_report.prose_words(report / 'sections' / f'{name}.tex')
                words.append((f'{name}: {n} words (cap {cap})', n <= cap))
        results.append(('(c) words', all(ok for _, ok in words), [w for w, _ in words] or ['no capped section changed']))

        problems = lint_report.lint_tex(report)
        if not do_build:
            results.append(('(d) lint', not problems, [' | '.join(map(str, p)) for p in problems] +
                            ['.tex only (--no-build)']))
            results.append(('(e) pages', True, ['SKIPPED (--no-build)']))
            return results
        if not build(report):
            results.append(('(d) lint', False, ['the report does not build (latexmk failed)']))
            return results
        problems += lint_report.lint_build(report)
        lines, too_long = lint_report.page_table(report)
        results.append(('(d) lint', not problems, [' | '.join(map(str, p)) for p in problems] or ['0 problems']))
        body = lines[-1].split()[-1]
        results.append(('(e) pages', not too_long, [f'body before the references: {body} pages (limit 8)']))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('pr', nargs='?', type=int, help='GitHub PR number')
    parser.add_argument('--head', help='local branch or commit to check instead of a PR')
    parser.add_argument('--author', choices=list(NAME_KEYS), help='member who opened it (with --head)')
    parser.add_argument('--base', default='origin/main')
    parser.add_argument('--no-build', action='store_true', help='skip the LaTeX build: (d) .tex lint only, (e) skipped')
    args = parser.parse_args()
    if args.pr is not None:
        names = login_to_name()
        print('GitHub login -> commit author name -> member:')
        for login, name in names.items():
            print(f'  {login:<18}{name:<26}{member_of(login, name)}')
        info = subprocess.run(['gh', 'pr', 'view', str(args.pr), '--json', 'author,headRefOid', '--jq',
                               '.author.login + " " + .headRefOid'], cwd=REPO, capture_output=True, text=True,
                              check=True).stdout.split()
        login, head = info
        git('fetch', '-q', 'origin', f'pull/{args.pr}/head')
        member = member_of(login, names.get(login, ''))
        if member is None:
            sys.exit(f'cannot map login {login} to a member')
    elif args.head and args.author:
        login, head, member = '(local)', git('rev-parse', args.head), args.author
    else:
        sys.exit('give a PR number, or --head and --author')
    base = git('rev-parse', args.base)
    print(f'PR {args.pr or args.head}: author {login} = {member}; head {head[:7]}; base {args.base} {base[:7]}')
    results = run_checks(base, head, member, not args.no_build)
    for check, ok, details in results:
        print(f'{check:<12} {"PASS" if ok else "FAIL"}')
        print(*[f'    {d}' for d in details], sep='\n')
    print('SAFE TO MERGE' if all(ok for _, ok, _ in results) else 'NOT SAFE: fix the FAIL lines first')
    sys.exit(0 if all(ok for _, ok, _ in results) else 1)


if __name__ == '__main__':
    main()

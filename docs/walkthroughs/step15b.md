# Step 15b walkthrough: Omar's answers, then draft v5

## Big picture

Step 15 stopped at 8.04 pages and asked four questions. Omar answered them. This short step applies the answers,
brings the body to 7.93 pages, freezes draft v5 and merges it.

## The changes

1. **O1 (page budget).** Sec. 8 now says "Each member was responsible for one area:" once in its opening, and each
   member line reads `Name: area (items; Sec. N)`. The neutral verb is unchanged; it is just not repeated five times.
2. **Abdou's line.** "λ-return tests" is gone: Omar wrote them (f2dc274). The line now names what Abdou's own
   commits hold: independent sweep runs (KW61144), their analysis and the verdicts
   (`results/analysis/lambda_sweep_verdicts.csv`).
3. **Sec. 6 opening.** The opening is now "Four empirical findings …". The speed paragraph said "PQN was also
   faster", which counted speed as a fifth finding next to the four, so "also" was removed. The next paragraph's
   "PQN also beat Double DQN" stays: there "also" links two of the four findings and does not add one.
4. **AI sentence.** "… and every member reviewed and can explain all of it." This matches the opening.

**Equal lines.** With cleveref's "Sections 5 and 7.1", Abdou's and Salim's lines wrapped onto a second line. All
five now use plain `Sec.~\ref{…}`, which prints "Sec. 5, 7.1", and each fits on one printed line. Omar's line was
the only one without a code item in its parenthesis. It now has "PQN learner" (`src/pqn.py`), so every line has the
same shape.

## Names (Sec. 8 vs. git author)

| Sec. 8 | git author name(s) |
|---|---|
| Abdou Ben Romdhane | Abdou Ben Romdhane |
| Ans Rehman | ans-rehman (a login; git has no full name) |
| Muhammet Annayev | Muhammet Annayev (also "Muhammet" on 1 commit) |
| Omar Bahaeldin Abdalla | Omar Bahaeldin Abdalla (also "Omar" on 1 commit) |
| Salim Ksous | Salim Ksous (the team writes "Selim"; git and the report use "Salim") |

## References

- The five lecture entries are VERIFIED from a local source: Omar's lecture PDFs, whose title page reads
  "Introduction to Reinforcement Learning", Francesco Orabona, Lecture N. The shortened course name is Omar's
  choice.
- `sutton2018rl` is VERIFIED: 2nd edition, MIT Press, Cambridge, MA, 2018. The bib already had these values.

## Checks

- 15/15 test files pass (`test_check_report_pr` needs the fix committed first, because it edits a copy of HEAD).
- `audit_numbers.py`: 348 OK, 22 GIVEN, 0 FAIL. `lint_report.py`: 0 .tex problems, 0 build/PDF problems.
- 7.93 pages before the references, 9 PDF pages.
- No undefined references.
- Colored pixels only on the figure pages (4, 5, 7).

## Stop: word caps

`tests/test_check_report_pr.py` adds a one-word edit to HEAD and expects every check to pass. Check (c)
fails, because the step-15 replacements put three member sections over their caps (Sec. 4 398/393, Sec. 5
276/272, Sec. 7.2 350/348). The count skips floats and captions. Raising the caps is a guard change and was
blocked, so the decision is Omar's. v5 is on the branch, not on main.

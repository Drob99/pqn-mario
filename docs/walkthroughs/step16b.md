# Step 16b walkthrough: freeze and submission files

## Big picture

This is the last step before the 23:59 deadline. It decides on one late branch, fixes the title block, builds the
final PDF under its submission name, and tags the commit that is submitted.

## 1. muhammet/changing-lambda (25b930e): not merged

The branch has four commits by Muhammet Annayev (Dec 4, 17:42-22:37): staged and scheduled λ decay, its runs, and
HTML charts. It changes `src/pqn.py`, `scripts/train_pqn.py`, `scripts/export_data.py` and `scripts/test_pqn.py`, and
it adds results outside `results/exploratory/` (`results/*.html`, `results/data/lambda_decay/`). Under Omar's rule
that breaks the data freeze, so it is kept for the presentation (step 16c). Sec. 9 gets one sentence without numbers:
"After the experiments reported here, we began testing schedules that change λ during training; these runs are
preliminary and are not part of this evaluation."

## 3. Title block

- The five names in the given order.
- The course line "CS224 Reinforcement Learning, KAUST, Fall 2026".
- The repository URL in the `\date` slot under the names. The abstract footnote that held the same link was
  removed, so the link appears once.
- `\hypersetup{pdftitle=…, pdfauthor=…}` sets the PDF metadata.

## 5. The submission file

`report/CS224_PQN_Mario_Report.pdf` is a copy of `report/build/main.pdf` from this commit. The README's first
paragraph links to it.

## Checks

- 15/15 test files pass.
- Audit: 348 OK, 22 GIVEN, 0 FAIL. Lint: 0/0. No undefined references.
- 7.95 pages before the references, 9 PDF pages.

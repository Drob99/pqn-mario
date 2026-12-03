# Step 14 walkthrough: figure determinism, environment check, ready-made cuts

## Big picture

The report is nearly frozen. This step makes the last generated files reproducible byte for byte, confirms the
Python environment matches the lock file, and prepares, without applying, the cuts the team can use if a Friday
edit pushes the report past 8 pages. One line of code changed (`scripts/make_figures.py`), plus one test.

## 0. Status reports

CLAUDE.md asks each step to end with the full STATUS REPORT, printed in the chat and saved to
`docs/status/stepNN.md`. The files for 13a and 13b were complete. They now also carry the `Commit:` line, which the
file may omit, so they match the chat copy. The chat had ended those steps with a summary; this step prints both in
full.

## 1. Why the figures were not byte-identical, and the fix

A PDF written by matplotlib has an info dictionary:

```
/Producer (Matplotlib pdf backend v3.11.2)
/CreationDate (D:20261203104113+03'00')
```

The date is the moment of the build, so two builds from the same data always differ in those bytes. The xref table
at the end of the PDF also differs, because it stores the byte offset of every object, and those offsets shift when
the date line changes.

`save()` in `scripts/make_figures.py` now calls:

```python
fig.savefig(fig_dir / f'{name}.pdf', metadata={'CreationDate': None})
```

`None` tells matplotlib to leave the key out. Nothing else in the file depends on the time. The PNG previews are
untouched; they are not committed.

**The test.** `test_pdfs_deterministic` in `tests/test_figures.py` builds the three figures twice from the same
synthetic logs and compares the PDFs byte for byte. Two builds can fall in the same second, so a matching date
alone would prove nothing. The test therefore also asserts that `/CreationDate` is absent.

**The real figures.**
- Regenerated twice: the two runs gave identical bytes.
- Against the committed versions: the same text (`gs -sDEVICE=txtwrite`) and the same pixels at 150 dpi.
- Each file is 40 bytes smaller: the date line.
- The report, rebuilt, has the same text and pixels as draft v4 on all 9 pages, and is still 7.99 pages before the
  references.
- `report_draft_v4.pdf` was replaced, because it embeds the figures' bytes.

## 2. Environment

The shared venv was built with uv and has no pip, so `uv pip freeze` (read-only) lists it. It gives the same 47
`name==version` lines as `requirements.lock.txt`, including `torch==2.14.1+cu126`, `numpy==2.3.5`,
`gymnasium==1.4.0` and `matplotlib==3.11.2`.

## 3. Candidate cuts, and why page counting needs a build

Cutting words does not always cut pages. LaTeX places figures and tables ("floats") on pages of their own or at
page tops, and it stretches the space around them.

Each candidate was applied alone, the report was built, and the body length was read from `lint_report.py`. The
result:
- **Page 8 holds only text** (the end of 7.2, then 7.3, 8 and 9). A cut there moves the end of the body up by
  exactly one line, −0.02 pages.
- **A cut on pages 1–7** shortens its section, but the freed space is taken by the float layout. Page 8 still
  begins with the same sentence, so the body stays at 7.99.

`docs/checks/candidate_cuts.md` therefore has two groups:
- A: three page-8 sentences, together 7.93 pages;
- B: five earlier sentences that let an owner add text to their own section without changing the page count.

None is applied. Each sentence has no number and repeats or introduces something stated elsewhere.

## 4. verify.py

`starter/verify.py` calls `play_game`, which uses `make_env(start='1-1', one_stage=False)`: one game from 1-1
through the following stages until game over or 8-4, so it would enter 2-1 after 1-4. It was run exactly once, in
step 12a part B4, after SUBMISSION FIXED at 920b0df. It cleared 2 stages (1-1, 1-2), so it never reached 2-1.

## 5. Checks

- 15/15 test files pass.
- `audit_numbers.py`: 348 OK, 21 GIVEN, 0 FAIL.
- `lint_report.py`: 0 problems, 7.99 pages before the references.

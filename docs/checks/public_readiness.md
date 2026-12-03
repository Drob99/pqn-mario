# Public-readiness check (step 13b)

Is `Drob99/pqn-mario` safe to make public if the TA needs it? This check made no change to permissions, visibility or
history. It scanned every commit on every branch (`git log --all -p`). Binary files (`*.gz`, `*.pdf`, `*.pt`,
`*.png`) were excluded from the text scan, and their names were listed separately.

**Verdict: no secret, token, key, password, student ID or phone number in any commit. Nothing needs a history rewrite.
Two items for Omar to accept or not (A and B below).**

| Check | How | Result |
|---|---|---|
| `CLAUDE.md` ever committed | `git log --all -- CLAUDE.md '**/CLAUDE.md'` | **Never** (0 commits). `.gitignore` l.40 ignores it |
| `docs/tasks/` ever committed | `git log --all -- docs/tasks` | **Never** (0 commits). `.gitignore` l.43 ignores it |
| Secret-looking file names (`.env`, `*.pem`, `id_rsa`, `*.key`, `.netrc`, `settings.local`, `secret`, `token`, `credential`, `cookie`) | every path ever committed | none |
| Tokens and keys in content: GitHub (`ghp_`, `gho_`, `github_pat_`), AWS (`AKIA…`), `sk-…`, Slack (`xoxb-`/`xoxp-`), Hugging Face (`hf_…`), private-key blocks, `api_key=`, `password=`, `secret=`, `token="…"` | regex over the full text history (2.9 MB) | **none**. The only matches are two lines of the step 08d log that *describe* an earlier scan |
| Email addresses that are not commit authors | every address in the content, minus the authors' and committers' addresses | only placeholders and tooling: `git@github.com` (remote URLs), `username@glogin…`/`username@ilogin…` (docs), `noreply@anthropic.com` (twice, in the step 08d log describing the removed attribution lines) |
| AI attribution in commit messages | `git log --all --format=%B` grep `co-authored`, `generated with`, `claude-session`, `anthropic` | none (removed by the step 08d history rewrite) |
| Student IDs, phone numbers | regex: "student/KAUST id", 9-digit IDs, `+966`, Saudi mobile numbers | none. "WhatsApp" appears only as the place where task files are shared |
| Private notes about members | grep in docs/ and PROJECT_LOG for judgments about people | none. The team docs are `docs/TEAM.md` (how to work) and `docs/group/*.pdf` (paper-choice memo, PQN explainer) |
| Copyrighted PDFs | every `.pdf` ever committed | only our own: `docs/group/*.pdf`, `report/draft/*.pdf`, `report/figures/*.pdf`. The papers and the handout (`docs/papers/`) were never committed |

## For Omar

- **A. A personal email address is the author of 1 commit.** It was found and deliberately left in place in step 08d.
  The repo was private then. If the repo goes public, that address becomes visible in `git log`. Removing it means
  rewriting history (`git filter-repo --mailmap`), which changes every later commit hash. Not done; ask first.
- **B. The Ibex username and paths appear in 113 files** (3,515 lines at HEAD). Examples: `/ibex/user/abdaob0b/...`
  in `results/heldout/*.csv` checkpoint paths, the job logs, and the handoff notes. That is an account name, not a
  secret, and the held-out CSVs need those paths as recorded (summary.csv reproduces from them). Acceptable for a
  course repo, in my view.
- Members' full names are in the report, `docs/TEAM.md` and the commit authors. That is expected for a graded
  group project.

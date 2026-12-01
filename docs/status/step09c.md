STATUS REPORT — step09c
Goal of this step:
  Give Muhammet (annayem) read access to the checkpoints with a traverse-only ACL (option A), after making
  sure nothing private becomes readable; document every checkpoint path.

What I built:
  ACL on /ibex/user/abdaob0b   user:annayem:--x (traverse only)
  chmod (approved)             600: cs224-mario-backup-2026-12-01.bundle, claude-settings.json.bak,
                                    idents_before.txt, idents_after.txt
                               700: pqn-mario-clean/, cs224/ (hw6);  o-rx: cs224-mario/.git
  docs/checkpoint_access.md    access mechanism, no listing of the top folder, exact paths per condition,
                               file names, sizes, Muhammet's own check
  PROJECT_LOG.md, docs/walkthroughs/step09c.md

How I verified it:
  id annayem -> uid=218613(annayem)
  getfacl before: user::rwx group::--- other::---
  getfacl after:  user::rwx user:annayem:--x group::--- mask::--x other::---   (ls: drwx--x---+)
  audit (before setfacl): find for *.env/*token*/*secret*/*credential*/*.pem/*.key/id_*/*.bak/*.bundle/
    CLAUDE.md*/idents*/*netrc* (world-readable) and grep for gmail/ghp_/github_pat_/sk-/private keys/
    password=/api_key -> only the bundle, settings backup and idents files; no secrets
  already private (600): CLAUDE.md, CLAUDE.md.bak, .bashrc.bak-2026-11-30, docs/tasks/*.md
  after chmods: walk of what "other" can reach -> 22,719 files: cs224-mario 22,700 (.venv 21,624, runs 757,
    results 95, docs 60, ...), .cache 19; none of CLAUDE*/docs/tasks/bundle/idents/.git/cs224/pqn-mario-clean
  submission checkpoint runs/cand5m_pqn/ln_on/1/checkpoints/final.pt: in the readable list; every path level
    o+x, file -rw-r--r--; 538 .pt files readable in total
  git still works for Omar after .git o-rx (commit + push 6a269b5)
  git diff --stat 0caf77d -- starter/ -> empty

Results / measurements:
  Checkpoints for §d/§j: pqn and ddqn 3 x 20 step files each (682 MB) + finals; pqn_noln, pqn_lambda0,
  pqn_epochs2/4 finals present; λ sweep running (56893916: tasks 0-8 R, 9-11 PD at 01:59); LN placement planned.

Expected vs. observed (verdicts):
  As planned. Not tested from annayem's own account (only he can); his check is in checkpoint_access.md.

Surprises / risks:
  - Two readable items outside "working files and runs": /ibex/user/abdaob0b/.cache/uv (19 files, the
    git-filter-repo wheel from step 08d) and cs224-mario/.claude/scheduled_tasks.lock (Claude Code session
    lock: session id, pid). Harmless, but not changed without your OK.
  - The working repo's .git still holds pre-rewrite objects (reflog) until gc; now unreadable to others.

Questions for Omar:
  1. Make /ibex/user/abdaob0b/.cache and cs224-mario/.claude private too (chmod 700)?

Suggested next step: Muhammet runs his access check (muhammet-01) and posts the result.
Walkthrough:             docs/walkthroughs/step09c.md

FOLLOW-UP (Omar approved Q1)
  chmod 700 /ibex/user/abdaob0b/.cache /ibex/user/abdaob0b/cs224-mario/.claude -> drwx------ both
  walk of what "other" can reach -> 22,711 files, all under cs224-mario: .venv 21,624, runs 766, results 95,
    docs 63, dcgm 37, scripts 34, report 34, src 15, slurm 15, starter 14, share 8, submission 1, + 5 top-level
    files (README.md, PROJECT_LOG.md, requirements.lock.txt, .gitignore, CS224_Final_Project_v1.1.zip)
  runs/cand5m_pqn/ln_on/1/checkpoints/final.pt -> still readable
  Questions for Omar: none.

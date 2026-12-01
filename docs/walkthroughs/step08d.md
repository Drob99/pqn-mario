# Step 08d: cleaning the git history

## Big picture

Teammates are about to clone the repo. Before they do, the history should contain only project
material:
- no AI attribution lines in commit messages;
- no assistant rules file.

Rewriting history changes every commit hash. That is cheap now, when nobody else has a clone. It
would be painful later. So it was done once, with a backup, and the hashes the project's own
documents cite were updated to match.

## The steps, and why each one is there

1. **Settings and rule.**
   - `~/.claude/settings.json` gets `"attribution": {"commit": "", "pr": ""}`, so future sessions
     add no attribution lines.
   - The local rules file gets the same rule (Working protocol, item 8), which covers the current
     session.
2. **Inventory before touching anything.**
   - `git log --all --format=%B | grep -iE "co-authored|generated with|claude"` found 49 identical
     `Co-Authored-By` lines, plus 5 content lines that named the rules file or the assistant.
   - The identity list showed two authors (Omar's KAUST and personal addresses). They were left
     as they are, as asked.
3. **Backup.**
   - `git bundle create … --all` packs every commit and ref into one file.
   - `git bundle verify` and a test clone (49 commits, same HEAD) show it can restore the old repo:
     `git clone <bundle>`.
4. **Rewrite in a fresh clone, never in the working repo.**
   - `git filter-repo` refuses to run in a non-fresh clone, as a safety check. A fresh clone also
     keeps the working repo, and the live jobs that read it, out of harm's way.
   - `--path CLAUDE.md --invert-paths` removes that path from every commit.
   - `--message-callback` is a small Python function applied to each message. It:
     - deletes the attribution line;
     - makes five exact string replacements;
     - fails loudly if any "claude", "co-authored" or "generated with" is left.
   - filter-repo drops commits that become empty. One commit had changed only the rules file, so
     49 commits became 48.
5. **Hashes.**
   - filter-repo writes `.git/filter-repo/commit-map` (old → new).
   - A scan of PROJECT_LOG.md, docs/ and results/ looked for 7–40-character hex tokens that are
     prefixes of old commits. Each one was replaced with the new hash at the same length.
   - A second scan found none left. The one citation of the dropped commit was reworded.
   - `docs/history_commit_map.txt` keeps the map, because run summaries store the commit they ran
     at and must stay traceable.
6. **Force-push with a lease.** `--force-with-lease=main:<old hash>` overwrites GitHub only if
   `main` is still exactly the commit we backed up, so nobody else's push could be lost.
7. **Working repo.**
   - `git fetch` + `git reset --hard origin/main` moves it onto the new history.
   - Reset rewrites only tracked files, so `runs/` (ignored logs and checkpoints) is untouched. A
     before/after listing of path, size and mtime proved it.
   - The rules file is restored from the backup and listed in `.gitignore`: it exists locally but
     can never be committed again.

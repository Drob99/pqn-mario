# Step 09c: read access to the checkpoints for Muhammet

## Big picture

- Muhammet runs the held-out evaluation (preregistration §d). It needs Omar's checkpoints, which
  live in `/ibex/user/abdaob0b`. That folder is private, and there is no shared Unix group.
- The smallest grant that works is a per-user ACL that lets one person pass through the top folder
  without listing it. Everything inside the project is already world-readable.
- The other half of the job: before opening the door, make sure nothing private sits behind it.

## What was done, in order

1. **Audit first, then open.** Once the ACL exists, every world-readable file under the folder is
   readable to `annayem` by path. So the audit ran before `setfacl`:
   - a search for secret-looking names and strings (none found);
   - a list of the top-level items and their permissions.
2. **`setfacl -m u:annayem:x /ibex/user/abdaob0b`.**
   - POSIX ACLs add named-user entries on top of the owner/group/other bits.
   - `x` on a directory means "may pass through to a known name". `r` would mean "may list it",
     and it is not given.
   - The `mask::--x` line is the upper limit for named entries. `ls -l` shows it in the group
     column (`drwx--x---+`), but the group entry itself stays `---`. The `+` marks that an ACL
     exists.
3. **Tightening** (each item approved by Omar; plain `chmod`, reversible, nothing deleted):

   | item | why it is sensitive | change |
   |---|---|---|
   | history bundle | the pre-rewrite history | 600 |
   | `idents_*.txt` | personal email | 600 |
   | settings backup | private settings | 600 |
   | `pqn-mario-clean/` | the old-history rewrite clone | 700 |
   | `cs224/` | homework from the same course | 700 |
   | `cs224-mario/.git` | still holds pre-rewrite objects through the reflog | `o-rx` |

   Git keeps working for Omar, because the owner bits are unchanged.
4. **What remains readable.** A `find` that walks the tree the way "other" permissions allow:
   - it enters a directory only if it has `o+x`;
   - it counts a file only if it has `o+r`.

   This gives 22,719 files. They are the `cs224-mario` working tree (mostly `.venv` and `runs/`) and
   19 uv-cache files. The submission checkpoint is readable at every level of its path.
5. **`docs/checkpoint_access.md`.** How access works, that the top folder cannot be listed, the
   exact checkpoint file names (PQN rounded to 512-step rollouts, DDQN on round numbers), one row
   per condition with its path and status, and the three `ls` commands Muhammet runs himself.

## Follow-up (Omar approved)

`.cache` and `cs224-mario/.claude` were made private (chmod 700). The same walk now finds 22,711 readable
files, all inside the `cs224-mario` working tree. The submission checkpoint is still readable at every level.

STATUS REPORT — step08b
Goal of this step:
  Make the repo usable by the whole group, with no new experiments: GitHub remote + push; training
  logs in git for members without Ibex; README.md (draft); docs/TEAM.md.

What I built:
  git remote origin            git@github.com:Drob99/pqn-mario.git (added; NOT pushed, see below)
  scripts/export_data.py       runs/<exp>/.../{updates,episodes}.csv <-> results/data/<same>.csv.gz;
                               finished runs only; deterministic gzip; --unpack never overwrites
  results/data/                56 files, 7.7 MiB (8,079,061 bytes): cand5m_pqn, pqn_smoke, pqn_diag,
                               pqn_mario, pqn_stress, ddqn_ref, ddqn_explore_go (cand5m_ddqn: after it finishes)
  README.md                    draft: project, layout, setup, tests, training, analysis, verify.py, results
  docs/TEAM.md                 rules for everyone; 7 Ibex lessons; how a non-Ibex member works
  PROJECT_LOG.md               step08b entry (+ the 08a answer: citation stays SUMMARY.md + 07b update)
  docs/walkthroughs/step08b.md

How I verified it (cn509-07-l):
  ssh -o BatchMode=yes -T git@github.com -> "Permission denied (publickey)" -> push not attempted further
  python scripts/export_data.py -> 56 files; second export -> identical sha256 for all 56
  zcat results/data/X.csv.gz | cmp - runs/X.csv -> 0 differences (all 56)
  git clone of commit a41084f into the scratchpad:
    du: 18 MB files + 20 MB .git
    export_data.py --unpack -> 56 CSVs; analyse_cand5m.py -> cand5m.md byte-identical to the Ibex one
    analyse_preflight / analyse_overnight / analyse_pqn_smoke -> exit 0 (greedy columns empty, no checkpoints)
    test_vec_env.py -> VEC_ENV_TESTS_OK (28 s); test_pqn.py -> PQN_TESTS_OK (27 s)
  git diff --stat 0caf77d -- starter/  -> empty

Results / measurements:
  Repo size: 18 MB working tree + 20 MB .git (clone), well under ~100 MB.
  Logs: ~28 MB CSV -> 7.7 MiB gzip. DDQN 5M logs will add well under 1 MB.

Expected vs. observed (verdicts):
  Push: expected to need credentials; it did -> stopped as instructed.
  Data export: fits easily; analysis reproduces exactly from a clone.

Surprises / risks:
  - ~/.ssh/config has a global "IdentityFile ~/.ssh/ksl-internal" (no Host line); that key is not on GitHub.
  - Analysis scripts run in a clone without checkpoints rewrite results/smoke/* with empty greedy
    columns; README and TEAM.md say not to commit those over the Ibex versions.
  - Pushing publishes the repo to GitHub: PROJECT_LOG, docs and commit author emails go with it.
    Check that Drob99/pqn-mario is private (or that the group is fine with public).

Questions for Omar:
  1. Set up GitHub access from Ibex (one-time; run these with "! " in this session or in your own shell):
       ssh-keygen -t ed25519 -f ~/.ssh/github_ed25519 -C "ibex-cs224"
       printf 'Host github.com\n  HostName github.com\n  User git\n  IdentityFile ~/.ssh/github_ed25519\n  IdentitiesOnly yes\n' >> ~/.ssh/config
       cat ~/.ssh/github_ed25519.pub
     Add the printed key at GitHub -> Settings -> SSH and GPG keys -> New SSH key, on an account with
     write access to Drob99/pqn-mario (if the repo is a teammate's, they add you as a collaborator).
     Check:  ssh -T git@github.com   -> "Hi <user>! You've successfully authenticated ..."
     Then tell me, and I will run:  git push -u origin --all
  2. Is Drob99/pqn-mario private?

Suggested next step: after access is set up, push; when 56840882 finishes, export its logs and run analyse_cand5m.py.
Walkthrough:             docs/walkthroughs/step08b.md

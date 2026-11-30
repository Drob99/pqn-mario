```
STATUS REPORT — step00
Goal of this step:
  Set up the repo with the CLAUDE.md layout, add the unchanged starter code, build the pinned
  environment, pass the three README checks, and write Ibex notes with a doc link for each fact.

What I built:
  docs/ibex_notes.md           Ibex notes (login nodes, interactive CPU/GPU srun, tmux, sbatch/arrays,
                               storage, usage); every fact cites a docs.hpc.kaust.edu.sa URL
  starter/                     exact copy of the zip's final_project/ (10 files, sha256-identical)
  src/ scripts/ slurm/ runs/ results/ report/   empty folders (.gitkeep)
  .gitignore                   ignores .venv/, runs/** (except summary.json/csv), *.pt (except
                               starter/pretrained.pt), the zip, __pycache__, slurm-*.out
  .venv/ (not in git)          Python 3.13.18 plus the README's pinned packages (6.3 GB)
  requirements.lock.txt        uv pip freeze: the exact versions of all 38 packages
  PROJECT_LOG.md               step00 entry: decisions, prediction, observed numbers
  docs/walkthroughs/step00.md  walkthrough
  docs/status/step00.md        this report (rule added to CLAUDE.md under "STATUS REPORT format")

How I verified it (on compute node cn504-24, Slurm job 56766110, 8 CPUs, 32 GB, no GPU; not a login node):
  sha256 of zip contents vs starter/       -> identical, before and after the checks
  git check-ignore on sample paths         -> summary.json tracked; ckpt.pt and log.csv ignored;
                                              starter/pretrained.pt tracked
  cd starter && python mario_env.py        -> MARIO_ENV_OK                              (0.49 s)
  python ddqn.py                           -> MarioQNet / ReplayBuffer / DDQN target / Agent
                                              sanity checks passed                      (7.56 s)
  python verify.py pretrained.pt           -> STAGES CLEARED: 2, GAME SCORE: 38650
                                              (4.60 s, peak RSS 750 MB); same result on a second run

Results / measurements:
  torch 2.14.1+cu126, numpy 2.3.5, gymnasium 1.4.0, nes-py 9.0.1+cs224f26.4
  torch.cuda.is_available() = False here (CPU node), so CUDA is not tested yet
  The two installs took 5m10s and 5m29s

Expected vs. observed:
  Expected: all three checks pass and verify.py reports >= 2 stages.
  Observed: 2 stages, score 38650, deterministic. The prediction held.

Surprises / risks:
  - The KSL docs say nothing about tmux on Ibex (the only mention is the Shaheen III app list).
    The tmux section in ibex_notes.md is marked [not in docs] and records the pattern we use.
  - The quickstart GPU example uses "#SBATCH --memory=100G"; the other Ibex pages use --mem.
    I followed --mem.
  - The uv cache is at /home/abdaob0b/.cache/uv and holds 9.2 GB. The docs warn against
    package-manager caches in /home.
  - /ibex/user is not described as backed up, and the repo has no remote yet.
  - CUDA has not been tested; that happens on the first GPU allocation.
  - This session's allocation has a 3 h limit (TimeLimit=03:00:00).

Questions for Omar:
  1. git identity: I set a repo-local identity, user.name "Omar" plus your account email,
     because none was configured. Should I change it to your full name?
  2. Should I move the uv cache to /ibex/user (export UV_CACHE_DIR=/ibex/user/$USER/.cache/uv
     in ~/.bashrc, then delete the 9.2 GB in /home)? I haven't touched your shell config.
  3. Do you want a private GitHub/GitLab remote for backup? If so, which one?

Suggested next step: step01, a smoke-test script that runs the GPU checks (CUDA available, a few
  hundred env steps and steps/sec per CPU core) in a short glogin srun allocation.

Walkthrough:             docs/walkthroughs/step00.md
Commit:                  the commit that adds this file. A file cannot contain its own commit's
                         hash, so look it up: git log -1 --format=%h -- docs/status/step00.md
```

```
STATUS REPORT — step03a-2
Goal of this step:
  The PQN training loop: 16-env rollouts with lost life = terminal and the 2-1 guard as a bootstrapped
  truncation, per-update and per-episode logs, checkpoints; CPU tests. No GPU job submitted.

What I built:
  src/vec_env.py      HeldOutGuard: entering 2-1 -> truncated=True, info['held_out_guard']; in every make_vec_env game
  src/pqn.py          transition_flags, EpisodeLog (episodes.csv: raw return, length, lives lost, max_x,
                      furthest stage, stages cleared, end cause), collect_rollout, save/load_checkpoint
                      (starter save_policy fields + use_layernorm, reward_scale), train_pqn (updates.csv:
                      env steps, TD loss, grad norm, mean/max |Q|, max|Q| ratio to first update, epsilon,
                      steps/s; summary.json with the CLAUDE.md fields)
  scripts/test_pqn.py + guard/flags test, 2,000-step runs (LN on/off), checkpoint round trip
  PROJECT_LOG.md      init decision (deviation: authors use He-normal, pqn_atari.py l.44/53/62/67),
                      appended LayerNorm prediction (growth, not level), 03a-2 results
  docs/walkthroughs/step03a-1.md  init deviation added
  .gitignore          runs/test_*/

How I verified it:
  source scripts/env.sh && python scripts/test_pqn.py   (cn509-07-l, CPU, 22 s) -> PQN_TESTS_OK
  python scripts/test_vec_env.py -> VEC_ENV_TESTS_OK (lockstep test still passes with the guard)
  Guard on real Mario: pretrained policy from 1-4, 3 tries -> episodes ended at steps 126/219/123,
    best max_x 1202, 1-4 never cleared -> guard unit-tested with a fake env (1-4, 1-4, 2-1 -> flags F, F, T)
  git diff --stat 0caf77d -- starter/  -> empty

Results / measurements (2,000 env steps, 4 envs, CPU, reward_scale 1/15, 16 updates each):
  LN   episodes  end causes             last TD loss  max|Q| ratio  steps/s
  on   16        game_over, stall_kill  0.6625        4.37          268
  off  24        game_over, stall_kill  0.4865        30.36         290
  Logs: runs/test_pqn_ln{1,0}/0/{updates.csv, episodes.csv, summary.json, checkpoints/} (git-ignored)

Expected vs. observed:
  Prediction (LN-off: larger max|Q| growth, less stable TD loss, lower max_x) is for the 1M-step smoke
  runs. In 2k CPU steps the ratio already points that way (30x vs 4x); this proves nothing yet.

Surprises / risks:
  - The guard truncation bootstraps from max Q of the first 2-1 frame (the real final obs). That is a
    network prediction on a 2-1 frame used as a target value; no 2-1 transition is trained on.
  - The guard could not be exercised on real Mario (1-4 not cleared by the pretrained policy).
  - ~226 code lines added (139 pqn.py, 23 vec_env.py, 64 tests), above ~200.

Questions for Omar:
  1. Is bootstrapping from the first 2-1 frame acceptable, or should the guard fire one step earlier
     (on flag_get in 1-4), so no 2-1 frame is ever seen?

Suggested next step: 03a-3, scripts/train_pqn.py CLI + slurm/pqn_smoke.sbatch (6-task array) + DDQN reference.

Walkthrough:             docs/walkthroughs/step03a-2.md
Commit:                  the commit that adds this file. A file cannot contain its own commit's
                         hash, so look it up: git log -1 --format=%h -- docs/status/step03a-2.md
```

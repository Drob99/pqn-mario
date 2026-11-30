# Step 00 walkthrough: the project skeleton

## Big picture

This step contains no RL code yet. It builds the base that every later step stands on:

1. **A place for everything.** `starter/` holds the course code, and our code goes in `src/` and
   `scripts/`. Job scripts go in `slurm/`, logs in `runs/`, and final numbers in `results/`.
2. **A known-good environment.** We install the exact Python and package versions the course pins, so
   our emulator behaves like the graders'.
3. **A baseline fact.** We confirm that the course's own checkpoint gets its advertised result, 2
   stages cleared, on our install. If a later agent scores badly, this rules out "the install is
   broken" as the cause.
4. **Cluster notes.** `docs/ibex_notes.md` says how to get compute on Ibex, with a doc link for each
   fact.

Why keep `starter/` byte-for-byte unchanged? The grader runs `verify.py` with the course's
`mario_env.py`. If we changed those files, our numbers could quietly stop matching theirs. So we copy
them unchanged, prove the copy is identical with sha256 checksums, and later wrap or import them
instead of editing them (CLAUDE.md, "Do not edit the starter files").

## Files, in reading order

### `docs/ibex_notes.md`

Ibex facts, each tagged with its source page. The main points:
- **`glogin` for GPU jobs, `ilogin` for CPU jobs.**
- **Never compute on a login node.** Use `srun --pty ... bash -l` for an interactive shell on a
  compute node, or `sbatch` for long jobs.
- **Use `--array` for seeds.** Inside each task, `$SLURM_ARRAY_TASK_ID` becomes the seed.
- **Keep code and data in `/ibex/user/$USER`** (1.5 TB, fast). `/home` is small, slow, and not for
  jobs.

The tmux section is marked "[not in docs]": the KSL docs don't cover it, so it records the pattern
we actually use (tmux on the login node → `srun` → `claude`).

### `starter/` (unchanged course files)

The checks run three files from here:
- `mario_env.py`: the gymnasium wrapper around the NES emulator. Its `__main__` block makes an
  environment, takes one step, and asserts that the observation is `uint8` of shape `(4, 64, 84)`:
  4 stacked grayscale frames of 64×84. It also checks that `start='1-3'` really starts in world 1,
  stage 3.
- `ddqn.py`: the HW6 Double DQN. Its `__main__` block checks four things:
  - the Q-network outputs `(batch, n_actions)` and has no activation on the last layer, since
    Q-values can be negative;
  - the target network is frozen;
  - the replay buffer stores and returns transitions correctly;
  - a toy DDQN target, `y = r + γ (1 − done) Q_target(s', argmax_a Q_online(s', a))`, computes
    correctly.
- `verify.py`: the grading script. It seeds everything with 0 and hides the GPU. It loads a policy
  through `agent.load_policy(path)`, which is the submission interface we must keep. Then it plays one
  full game from 1-1 until Game Over and prints stages cleared and the game score.

### `.gitignore`

- `runs/**` ignores everything under `runs/`. `!runs/**/` re-includes the directories, which git
  needs before it can see any file inside them. `!runs/**/summary.json` and `!runs/**/summary.csv`
  then re-include the small summaries. I tested this with `git check-ignore`: `summary.json` is
  tracked, while `ckpt.pt` and `log.csv` are ignored.
- `*.pt` ignores checkpoints, except `starter/pretrained.pt` (5.7 MB). It is course code, and
  `verify.py` needs it.

### `requirements.lock.txt`

The output of `uv pip freeze`: all 38 packages with exact versions, including those the README
didn't pin, such as `pillow==13.0.0`. If the environment ever has to be rebuilt, this shows what
"working" looked like.

### `PROJECT_LOG.md`

The running log. This entry records the decisions, the prediction ("≥ 2 stages") and the observed
numbers.

## How to reproduce

```sh
cd /ibex/user/$USER/cs224-mario
uv venv --python 3.13 && source .venv/bin/activate
uv pip install --find-links starter/wheels "nes-py==9.0.1+cs224f26.4" "gym-super-mario-bros==9.1.0" "gymnasium==1.4.0" "numpy==2.3.5" pillow
uv pip install "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu126
cd starter
python mario_env.py              # -> MARIO_ENV_OK
python ddqn.py                   # -> 4 "... passed." lines
python verify.py pretrained.pt   # -> STAGES CLEARED: 2, GAME SCORE: 38650
```
All three were run inside an interactive allocation on compute node cn504-24, not on a login node.

## Things worth being able to say in the interview

- **Why `verify.py` gives the same score every run:** it calls `seed_everything(0)`, uses greedy
  actions (`exploit_only=True`), and runs on the CPU. With no randomness left, the same weights
  always play the same game.
- **Why the venv is on `/ibex/user` and not `/home`:** the docs say `/home` is slow NFS and not for
  jobs or environments.
- **Why the starter is not edited:** grading compatibility, as explained above.

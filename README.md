# PQN on Super Mario Bros (CS224 final project) — draft

We train an agent for the course's Super Mario Bros environment with **PQN** (Gallici et al.,
"Simplifying Deep Temporal Difference Learning": Q-learning with no target network and no replay
buffer, made stable by LayerNorm and λ-returns). We compare it with the course's Double DQN baseline
trained from scratch at the same budget, and run the paper's central ablation, PQN without LayerNorm.

| role | what | logs |
|---|---|---|
| baseline | starter DDQN (`starter/ddqn.py`), from scratch, 5M env steps, 3 seeds | `runs/cand5m_ddqn/<seed>` |
| method | PQN, LayerNorm on, 5M env steps, 3 seeds | `runs/cand5m_pqn/ln_on/<seed>` |
| ablation | PQN, LayerNorm off, otherwise identical | `runs/cand5m_pqn/ln_off/<seed>` |

Training starts at 1-1. Level 2-1 is the held-out evaluation level: no training run ever enters it
(the "2-1 guard" ends the episode), and nothing is tuned on it. `PROJECT_LOG.md` holds every
decision, prediction and result in order; read it to see why things are the way they are.

## Repository layout

```
starter/            course files, unchanged (read-only): env, DDQN, agent interface, verify.py
src/                our code: vec_env.py (16 parallel emulators), pqn.py + pqn_net.py (PQN),
                    explore_go.py, drnd.py (smoke tests of the two other candidate papers), runinfo.py
scripts/            entry points: tests, training, benchmarks, analysis, export_data.py
slurm/              sbatch scripts for Ibex (one per experiment; arrays = seeds / conditions)
submission/agent.py our load_policy(path) for starter/verify.py; loads PQN and DDQN checkpoints
runs/               logs + checkpoints (git-ignored, except each run's summary.json)
results/            tables and figures; results/data/ = the training logs, gzipped, tracked in git
docs/walkthroughs/  one explanation per step; docs/status/ = the step's status report
docs/TEAM.md        how to work in this repo (Ibex rules; working without Ibex)
PROJECT_LOG.md      running log of decisions and results
report/             LaTeX report
```

## Environment setup

As in `starter/README.md`, with the venv at the repo root and the wheel folder in `starter/`:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh        # if uv is missing
uv venv --python 3.13
source .venv/bin/activate
uv pip install --find-links starter/wheels "nes-py==9.0.1+cs224f26.4" "gym-super-mario-bros==9.1.0" "gymnasium==1.4.0" "numpy==2.3.5" pillow
uv pip install "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu126
uv pip install "matplotlib==3.11.2"
```

`requirements.lock.txt` lists the exact versions we resolved on Ibex. On a machine without CUDA the
same torch version from the default index works for the CPU tests.

Every command below starts with `source scripts/env.sh`. It activates the venv and sets
`PYTHONPATH=starter:.`, so our code imports the starter files instead of copying them.

## Tests (CPU, a few minutes)

```sh
source scripts/env.sh
(cd starter && python mario_env.py && python ddqn.py)   # the course's own checks
python scripts/test_vec_env.py                          # vector env == single starter envs
python scripts/test_pqn.py                              # λ-returns, LayerNorm switch, update, guard, ε, budget
```

Each prints a final `..._OK` line, or stops on the first failed assert.

## Training

On Ibex, through Slurm (see `docs/TEAM.md` before submitting anything):

```sh
sbatch slurm/cand5m_pqn.sbatch      # PQN, LN on/off x seeds 0-2, 5M steps (6 tasks, ~1.5 h each on 1 GPU)
sbatch slurm/cand5m_ddqn.sbatch     # DDQN baseline, seeds 0-2, 5M steps (3 tasks, ~11-16 h each)
```

One run by hand (a short check):

```sh
python scripts/train_pqn.py --print-grid                                  # what each array task runs
python scripts/train_pqn.py --name try --total-env-steps 2000            # a tiny PQN run -> runs/<exp>/try/0
python scripts/ddqn_ref.py --total-env-steps 1000000                      # starter DDQN, guarded and logged
```

A run writes `runs/<experiment>/[<name>/]<seed>/`: `summary.json` (config, git commit, seed, env steps,
wall-clock, steps/s, peak GPU memory), `episodes.csv` (one row per episode), `updates.csv` (PQN: one
row per update) and `checkpoints/`.

## Analysis

```sh
python scripts/export_data.py --unpack      # fresh clone only: results/data/*.csv.gz -> runs/*.csv
python scripts/analyse_cand5m.py            # final runs: ablation verdict, table, S-per-100k plot
python scripts/analyse_preflight.py         # step 07/07b: pre-flight and clipping stress test
python scripts/analyse_overnight.py         # step 06: candidate-paper comparison
python scripts/analyse_pqn_smoke.py         # step 03: first PQN smoke runs
```

The scripts write into `results/smoke/`. Without checkpoints (a fresh clone) the "greedy" columns
are empty; everything else is computed from the logs alone. Do not commit outputs regenerated that
way over the Ibex versions. After new runs finish on Ibex, `python scripts/export_data.py` adds their
logs to `results/data/`.

## Evaluating a checkpoint with the course's verify.py

Copy `submission/agent.py` and `src/pqn_net.py` next to `verify.py` (a copy of `starter/`, never
`starter/` itself), then `python verify.py path/to/model.pt`. verify.py plays into 2-1, so its results
are reported once at the end and are never used to choose settings.

## Where results live

- `PROJECT_LOG.md`: every verdict, with the criterion that was committed before the run.
- `results/smoke/`: tables (`*.md`, `*.json`) and figures (`*.png`); `SUMMARY.md` is the smoke-test memo.
- `results/data/`: the training logs behind every figure.
- `docs/status/stepNN.md`: what each step did, measured and found.

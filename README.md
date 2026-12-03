# PQN on Super Mario Bros (CS224 final project)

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

## Reproducing the report (every figure and table)

The report is `report/` (PDF: `report/draft/report_draft_v3.pdf`). Every number in its text and tables is
typed in the `.tex` file with a `% src:` comment that names the file and column it comes from;
`scripts/audit_numbers.py` checks each one against that file. The commands below regenerate those files
from what is in git. Run them from the repo root after `source scripts/env.sh`.

```sh
python scripts/export_data.py --unpack   # fresh clone: results/data/*.csv.gz -> runs/*/episodes.csv, updates.csv
python scripts/analyze_conditions.py     # results/analysis/criteria.csv   (Table 3 verdicts; S, clear share, f)
python scripts/make_figures.py           # report/figures/fig1_results.pdf, fig2_ablation.pdf, fig3_variations.pdf
python scripts/audit_numbers.py          # every report number vs. its cited file: expect "0 FAIL"
(cd report && latexmk)                   # report/build/main.pdf (TeX Live; on Ibex see report/README.md)
python scripts/lint_report.py            # style and build checks; prints pages before the references
```

| Report item | Made by | From |
|---|---|---|
| Fig. 1a, 2a, 3a–c (training curves, final S) | `make_figures.py` | `results/data/` (training logs) |
| Fig. 1b (2-1 max x per checkpoint) | `make_figures.py` | `results/heldout/summary.csv` |
| Fig. 2b (gradient norms) | `make_figures.py` | `results/data/*/updates.csv.gz` |
| Table 1 (hyperparameters) | typed | paper (App. E, Table 5), authors' code, `runs/cand5m_pqn/ln_on/0/summary.json` config |
| Table 2 (training and held-out results) | typed | `criteria.csv`, `results/heldout/summary.csv`, `results/run_hardware.csv` |
| Table 3 (decision-rule verdicts) | typed from `analyze_conditions.py`'s output | `results/analysis/criteria.csv` (from `results/data/`, `runs/*/summary.json`) |
| Table 4 (claims) and Sec. 5 diagnostics | typed | `criteria.csv`, `results/analysis/diagnostics.csv`, `run_hardware.csv` |

Three outputs need files that only exist on Ibex. They are committed, so the steps above do not need them:
- `results/analysis/diagnostics.csv` and `results/run_hardware.csv`: `python scripts/build_diagnostics.py`. It
  reads the final checkpoints (`runs/**/final.pt`, not in git) and the GPU type from `sacct`. Rerunning it on
  another node changes the 7th significant digit of some float32 values. No reported value changes.
- `results/heldout/summary.csv`: built from the two per-episode files of the held-out 2-1 evaluation. It reads
  each run's `summary.json` at the absolute checkpoint path recorded in those files. The step 12c command
  (it rebuilds the committed file byte for byte):
  ```sh
  python - <<'EOF'
  import csv
  from scripts.summarize_heldout import FIELDS, summarize
  rows = []
  for name, role in [('heldout_2-1.csv', 'main'), ('heldout_2-1_ddqn_g099.csv', 'supplementary')]:
      with open(f'results/heldout/{name}', encoding='utf-8', newline='') as f:
          rows += [dict(r, role=role) for r in summarize(list(csv.DictReader(f)))]
  with open('results/heldout/summary.csv', 'w', encoding='utf-8', newline='') as f:
      w = csv.DictWriter(f, fieldnames=FIELDS + ['role'], lineterminator='\n'); w.writeheader(); w.writerows(rows)
  EOF
  ```
  Do not run `scripts/summarize_heldout.py` with its defaults for this. It reads only the first file and
  writes no `role` column, and `make_figures.py` then stops, because the `ddqn_g099` rows are missing.

## Retraining every condition in the report (Ibex, Slurm)

Each task trains one seed from scratch for 5M environment steps, summed over the parallel environments. A
PQN run ends at 5,000,192 steps (whole 512-step rollouts); a DDQN run ends at exactly 5,000,000. Logs go to
`runs/<experiment>/...`. Afterwards, `python scripts/export_data.py` copies them into `results/data/`.

```sh
sbatch slurm/cand5m_pqn.sbatch        # PQN (LayerNorm on) + ablation (LayerNorm off), seeds 0-2   6 tasks, ~1.5 h
sbatch slurm/cand5m_ddqn.sbatch       # starter Double DQN baseline, gamma 0.9, seeds 0-2          3 tasks, ~11 h
sbatch slurm/ddqn_g099.sbatch         # DDQN with gamma 0.99 (supplementary), seeds 0-2            3 tasks, ~11 h
sbatch slurm/var_lambda.sbatch        # lambda = 0                                                 3 tasks
sbatch slurm/var_lambda_sweep.sbatch  # lambda = 1, 0.9, 0.35, 0.5                                 12 tasks
sbatch slurm/var_lnplace.sbatch       # LayerNorm on the dense layer only / on the convs only      6 tasks
sbatch slurm/var_epochs.sbatch        # E = 2 and E = 4 update epochs                              6 tasks
```

`python scripts/train_pqn.py --grid <name> --print-grid` shows the configuration of every array task.
The held-out 2-1 evaluation (`slurm/eval_heldout.sbatch`, `scripts/eval_heldout.py`) ran once, after the
submission was fixed. Its per-episode results are in `results/heldout/`. Do not rerun it for the report:
every new run is a new look at the held-out stage.

## Evaluating a checkpoint with the course's verify.py

Copy `submission/agent.py` and `submission/pqn_net.py` next to `verify.py` (a copy of `starter/`, never
`starter/` itself), then `python verify.py path/to/model.pt` (our submission: `submission/final.pt`).
verify.py plays into 2-1, so its results are reported once at the end and are never used to choose
settings.

## Where results live

- `PROJECT_LOG.md`: every verdict, with the criterion that was committed before the run.
- `results/smoke/`: tables (`*.md`, `*.json`) and figures (`*.png`); `SUMMARY.md` is the smoke-test memo.
- `results/data/`: the training logs behind every figure.
- `docs/status/stepNN.md`: what each step did, measured and found.

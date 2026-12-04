# PQN on Super Mario Bros (CS224 final project)

We train an agent for the course's Super Mario Bros environment with PQN (Gallici et al., 2025, "Simplifying Deep
Temporal Difference Learning"). PQN is Q-learning with no target network and no replay buffer; it uses LayerNorm,
parallel environments and λ-returns instead. We compare it with the course's Double DQN baseline, trained from
scratch with the same budget of 5M environment steps and 3 seeds. We also run three experiments: an ablation
without LayerNorm, a λ sweep (plus, post hoc, one schedule that changes λ during training), and a test of
where LayerNorm goes in the network. Training uses stage 1-1 onward;
stage 2-1 is held out and is never used for training or tuning. The report is [`report/CS224_PQN_Mario_Report.pdf`](report/CS224_PQN_Mario_Report.pdf).

## Run the submission with the course's verify.py

The submission is three files:
- `submission/agent.py`: the starter's `load_policy` interface;
- `submission/pqn_net.py`: the network that `agent.py` imports;
- `submission/final.pt`: the PQN agent, seed 1, chosen by the rule in `docs/preregistration.md`.

Set up the environment as in `starter/README.md`, with the venv at the repo root:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh        # if uv is missing
uv venv --python 3.13
source .venv/bin/activate
uv pip install --find-links starter/wheels "nes-py==9.0.1+cs224f26.4" "gym-super-mario-bros==9.1.0" "gymnasium==1.4.0" "numpy==2.3.5" pillow
uv pip install "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu126
uv pip install "matplotlib==3.11.2"
```

`requirements.lock.txt` lists the exact versions. `source scripts/env.sh` activates the venv and sets
`PYTHONPATH=starter:.`, so our code imports the starter files instead of copying them.

`verify.py` imports `agent` from its own folder. Run it from a copy of `starter/` that also holds our two files,
so `starter/` itself stays unchanged:

```sh
source scripts/env.sh
cp -r starter /tmp/verify_copy
cp submission/agent.py submission/pqn_net.py /tmp/verify_copy/
cd /tmp/verify_copy && python verify.py "$REPO_ROOT/submission/final.pt"
```

We ran it once, after the submission was fixed. It printed `STAGES CLEARED: 2` and `GAME SCORE: 40050`
(`results/heldout/verify_output.txt`). verify.py plays on into 2-1, the held-out stage, so it was never used to
choose anything.

## Rebuild every figure and table from results/

Every number in the report's text and tables has a `% src:` comment that names the file and column it comes
from, and `scripts/audit_numbers.py` checks each one against that file. These commands rebuild those files from
what is in git, also on a fresh clone:

```sh
source scripts/env.sh
python scripts/export_data.py --unpack   # results/data/*.csv.gz -> runs/*/episodes.csv, updates.csv
python scripts/analyze_conditions.py     # results/analysis/criteria.csv (decision-rule verdicts)
python scripts/summarize_heldout.py      # results/heldout/summary.csv (held-out 2-1 results)
python scripts/make_figures.py           # report/figures/fig1_results.pdf, fig2_ablation.pdf, fig3_variations.pdf
python scripts/audit_numbers.py          # every report number vs. its source file: expect "0 FAIL"
(cd report && latexmk)                   # report/build/main.pdf (TeX Live)
python scripts/lint_report.py            # style checks and pages before the references
for t in tests/test_*.py; do python "$t"; done   # unit tests (CPU)
```

| Report item | Made by | From |
|---|---|---|
| Fig. 1a, 2a, 3a–c (training curves, final S) | `make_figures.py` | `results/data/` (training logs) |
| Fig. 1b (2-1 max x per checkpoint) | `make_figures.py` | `results/heldout/summary.csv` |
| Fig. 2b (gradient norms) | `make_figures.py` | `results/data/*/updates.csv.gz` |
| Table 1 (hyperparameters) | typed | the paper (App. E, Table 5), the authors' code, `runs/cand5m_pqn/ln_on/0/summary.json` |
| Table 2 (training and held-out results) | typed | `criteria.csv`, `results/heldout/summary.csv`, `results/run_hardware.csv` |
| Table 3 (decision-rule verdicts) | typed | `results/analysis/criteria.csv` |
| Table 4 (claims vs. reality) | typed | `criteria.csv`, `results/analysis/diagnostics.csv`, `run_hardware.csv` |

Two committed files need the checkpoints, which are not in git: `results/analysis/diagnostics.csv` and
`results/run_hardware.csv`, made by `scripts/build_diagnostics.py` on Ibex.

## Retrain

Each task trains one seed from scratch for 5M environment steps, summed over the parallel environments. A PQN run
ends at 5,000,192 steps (whole 512-step rollouts); a DDQN run ends at exactly 5,000,000. The scripts are for the
KAUST Ibex cluster (Slurm):

```sh
sbatch slurm/cand5m_pqn.sbatch        # PQN with and without LayerNorm, seeds 0-2      6 tasks, ~1.5 h each
sbatch slurm/cand5m_ddqn.sbatch       # Double DQN baseline, gamma 0.9, seeds 0-2       3 tasks, ~11 h each
sbatch slurm/ddqn_g099.sbatch         # Double DQN with gamma 0.99, seeds 0-2           3 tasks, ~11 h each
sbatch slurm/var_lambda.sbatch        # lambda = 0                                      3 tasks
sbatch slurm/var_lambda_sweep.sbatch  # lambda = 0.35, 0.5, 0.9, 1                      12 tasks
sbatch slurm/var_lnplace.sbatch       # LayerNorm on the dense layer only / convs only  6 tasks
sbatch slurm/var_epochs.sbatch        # E = 2 and E = 4 update epochs                   6 tasks
sbatch slurm/lambda_decay.sbatch      # staged λ schedule 1 -> 0.65 -> 0 (post hoc)       3 tasks
```

A short run by hand: `python scripts/train_pqn.py --name try --total-env-steps 2000`.
`python scripts/train_pqn.py --grid <name> --print-grid` shows what each array task runs. A run writes
`runs/<experiment>/[<name>/]<seed>/`, with `summary.json` (config, git commit, seed, environment steps,
wall-clock time, steps per second, peak GPU memory), `episodes.csv`, `updates.csv` and `checkpoints/`.
`python scripts/export_data.py` then copies the logs into `results/data/`. The held-out evaluation
(`scripts/eval_heldout.py`) ran once, after the submission was fixed; rerunning it would be a new look at 2-1.

## Repository layout

```
starter/      the course files, unchanged: environment, Double DQN, agent interface, verify.py
src/          our code: parallel environments, PQN learner and network, smoke tests of two other papers
submission/   the submitted agent: agent.py, pqn_net.py, final.pt
scripts/      entry points: training, evaluation, analysis, figures, report checks
slurm/        sbatch scripts for Ibex, one per experiment (array tasks = seeds and conditions)
tests/        unit tests for the analysis, figures, report checks and submission
results/      training logs (results/data/), analysis tables, held-out results, figures; exploratory/ holds
              interactive plots of the λ-schedule runs that the report does not use
runs/         one summary.json per run (logs and checkpoints are not in git)
report/       the LaTeX report and its drafts (report/draft/)
docs/         the development log: per-step walkthroughs and status reports, checks, plans, preregistration
share/        a note on sharing checkpoints with team members
PROJECT_LOG.md   the running log of decisions, predictions and results
```

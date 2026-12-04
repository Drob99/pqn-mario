"""Command line for one PQN run (src/pqn.py), or one task of a Slurm array grid.

The Slurm array passes only an index; GRIDS maps it to a run in this one place, so `--print-grid` shows
what each task will do. Runs log to runs/<experiment>/<name>/<seed>/.

  python scripts/train_pqn.py --array-index 3          # smoke task 3
  python scripts/train_pqn.py --grid diag --array-index 2 --experiment pqn_diag
  python scripts/train_pqn.py --grid mario --array-index 0 --experiment pqn_mario
  python scripts/train_pqn.py --grid stress --array-index 0 --experiment pqn_stress
  python scripts/train_pqn.py --grid cand5m --array-index 0 --experiment cand5m_pqn --total-env-steps 5000000
  python scripts/train_pqn.py --grid var_lambda --array-index 0 --experiment var_lambda --total-env-steps 5000000
  python scripts/train_pqn.py --grid lambda_sweep --array-index 0 --experiment var_lambda --total-env-steps 5000000
  python scripts/train_pqn.py --grid lambda_decay --array-index 0 --experiment lambda_decay --total-env-steps 5000000
  python scripts/train_pqn.py --grid lambda_hold --array-index 0 --experiment lambda_hold --total-env-steps 5000000
  python scripts/train_pqn.py --grid var_epochs --array-index 0 --experiment var_epochs --total-env-steps 5000000
  python scripts/train_pqn.py --print-grid             # show all tasks
  python scripts/train_pqn.py --name x --no-layernorm --total-env-steps 2000   # a custom run
"""
import argparse
import dataclasses

from src.pqn import PQNConfig, train_pqn

# Each entry: a run name plus PQNConfig fields that differ from the defaults.
# Smoke grid: reward_scale 1/15 x LayerNorm on/off x seeds 0, 1; plus scale 1.0, seed 0.
SMOKE_GRID = [
    {'name': 'ln_on_rs15', 'use_layernorm': True, 'reward_scale': 1 / 15, 'seed': 0},
    {'name': 'ln_off_rs15', 'use_layernorm': False, 'reward_scale': 1 / 15, 'seed': 0},
    {'name': 'ln_on_rs15', 'use_layernorm': True, 'reward_scale': 1 / 15, 'seed': 1},
    {'name': 'ln_off_rs15', 'use_layernorm': False, 'reward_scale': 1 / 15, 'seed': 1},
    {'name': 'ln_on_rs1', 'use_layernorm': True, 'reward_scale': 1.0, 'seed': 0},
    {'name': 'ln_off_rs1', 'use_layernorm': False, 'reward_scale': 1.0, 'seed': 0},
]
# Diagnosis grid: from the smoke config (LN on, scale 1/15) change one thing per variant, 2 seeds.
BASE = {'use_layernorm': True, 'reward_scale': 1 / 15}
DIAG_GRID = [
    {'name': 'v1_reuse', **BASE, 'num_epochs': 8, 'seed': 0},   # each transition used 8x instead of 2x
    {'name': 'v1_reuse', **BASE, 'num_epochs': 8, 'seed': 1},
    {'name': 'v2_gamma', **BASE, 'gamma': 0.9, 'seed': 0},      # the starter DDQN's discount
    {'name': 'v2_gamma', **BASE, 'gamma': 0.9, 'seed': 1},
    {'name': 'v3_eps', **BASE, 'eps_finish': 0.05, 'eps_decay': 0.3, 'seed': 0},  # 1.0 -> 0.05 over 300k
    {'name': 'v3_eps', **BASE, 'eps_finish': 0.05, 'eps_decay': 0.3, 'seed': 1},
]
# Mario config: Table 5 except scale 1/15, 8 epochs (v1), eps 1.0 -> 0.05 over 300k (v3).
MARIO = {'reward_scale': 1 / 15, 'num_epochs': 8, 'eps_finish': 0.05, 'eps_decay_steps': 300_000}
MARIO_GRID = [{'name': f'ln_{"on" if ln else "off"}', **MARIO, 'use_layernorm': ln, 'seed': seed}
              for ln in (True, False) for seed in (0, 1)]
# Stress test: pqn_mario with gradient clipping off, same 4 tasks.
STRESS_GRID = [dict(run, max_grad_norm=None) for run in MARIO_GRID]
# Final candidates: pqn_mario (clipping 10), LN on = method, LN off = ablation,
# seeds 0, 1, 2; run at 5M env steps. Indices 0-2: LN on, seeds 0-2; 3-5: LN off, seeds 0-2.
CAND5M_GRID = [{'name': f'ln_{"on" if ln else "off"}', **MARIO, 'use_layernorm': ln, 'seed': seed}
               for ln in (True, False) for seed in (0, 1, 2)]
# Variation 1: the method (cand5m ln_on) with one-step targets, lambda = 0, seeds 0-2, 5M.
# The lambda = 0.65 arm is the existing cand5m_pqn/ln_on runs.
VAR_LAMBDA_GRID = [{'name': 'lam0', **MARIO, 'use_layernorm': True, 'lam': 0.0, 'seed': seed} for seed in (0, 1, 2)]
# Named configs, one per condition id in docs/conditions.md (docs/preregistration.md §f, §g).
# pqn_mario is the method (= cand5m ln_on); every variation differs from it in exactly one PQNConfig field
# (checked by test_variation_configs in scripts/test_pqn.py).
CONFIGS = {'pqn_mario': {**MARIO, 'use_layernorm': True}}
CONFIGS |= {f'pqn_lambda{tag}': {**CONFIGS['pqn_mario'], 'lam': lam}
            for tag, lam in (('0', 0.0), ('035', 0.35), ('050', 0.5), ('090', 0.9), ('100', 1.0))}
CONFIGS |= {f'pqn_epochs{e}': {**CONFIGS['pqn_mario'], 'num_epochs': e} for e in (2, 4)}
CONFIGS |= {f'pqn_ln_{site}': {**CONFIGS['pqn_mario'], 'placement': site}
            for site in ('dense', 'conv')}
# Experiment B: task order = §i priority, lambda 1 -> 0.9 -> 0.35 -> 0.5; 3 seeds each.
LAMBDA_SWEEP_GRID = [{'name': f'lam{tag}', **CONFIGS[f'pqn_lambda{tag}'], 'seed': seed}
                     for tag in ('100', '090', '035', '050') for seed in (0, 1, 2)]
# Start at 1, reach 0 at 4.5M steps, then train on one-step targets through 5M.
LAMBDA_DECAY_SCHEDULES = {
    'staged': {'lam_schedule': ((300_000, 0.65), (4_000_000, 0.65), (4_500_000, 0.0))},
    'linear': {'lam_schedule': ((4_500_000, 0.0),)},
    'cosine': {'lam_schedule': ((4_500_000, 0.0),), 'lam_interpolation': 'cosine'},
}
LAMBDA_DECAY_GRID = [{'name': name, **CONFIGS['pqn_mario'], 'lam': 1.0, **schedule, 'seed': seed}
                     for name, schedule in LAMBDA_DECAY_SCHEDULES.items() for seed in (0, 1, 2)]
LAMBDA_HOLD_SCHEDULES = {
    'linear': {'lam_schedule': ((1_000_000, 0.65),)},
    'cosine': {'lam_schedule': ((1_000_000, 0.65),), 'lam_interpolation': 'cosine'},
    'normal': {'lam_normal': (0.65, 0.25, 0.02, 1_000_000)},
}
LAMBDA_HOLD_GRID = [{'name': name, **CONFIGS['pqn_mario'], 'lam': 1.0, **schedule, 'seed': seed}
                    for name, schedule in LAMBDA_HOLD_SCHEDULES.items() for seed in (0, 1, 2)]
# Experiment C: epochs 2 first (§i tier 1), then 4; 3 seeds each.
VAR_EPOCHS_GRID = [{'name': f'e{e}', **CONFIGS[f'pqn_epochs{e}'], 'seed': seed} for e in (2, 4) for seed in (0, 1, 2)]
VAR_LNPLACE_GRID = [{'name': f'ln_{site}', **CONFIGS[f'pqn_ln_{site}'], 'seed': seed}
                    for site in ('dense', 'conv') for seed in (0, 1, 2)]
GRIDS = {'smoke': SMOKE_GRID, 'diag': DIAG_GRID, 'mario': MARIO_GRID, 'stress': STRESS_GRID, 'cand5m': CAND5M_GRID,
         'var_lambda': VAR_LAMBDA_GRID, 'lambda_sweep': LAMBDA_SWEEP_GRID, 'lambda_decay': LAMBDA_DECAY_GRID,
         'lambda_hold': LAMBDA_HOLD_GRID, 'var_epochs': VAR_EPOCHS_GRID, 'var_lnplace': VAR_LNPLACE_GRID}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--grid', choices=list(GRIDS), default='smoke')
    p.add_argument('--array-index', type=int, help='take the run name and settings from the chosen grid')
    p.add_argument('--print-grid', action='store_true')
    p.add_argument('--name', default='custom')
    p.add_argument('--no-layernorm', action='store_true')
    p.add_argument('--reward-scale', type=float, default=1.0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--total-env-steps', type=int, default=1_000_000, help='summed over envs')
    p.add_argument('--num-envs', type=int, default=16)
    p.add_argument('--experiment', default='pqn_smoke')
    return p.parse_args()


def config_from_args(args: argparse.Namespace) -> PQNConfig:
    run = dict(GRIDS[args.grid][args.array_index] if args.array_index is not None else
               {'name': args.name, 'use_layernorm': not args.no_layernorm, 'reward_scale': args.reward_scale,
                'seed': args.seed})
    name = run.pop('name')
    return PQNConfig(**run, total_steps=args.total_env_steps, num_envs=args.num_envs,
                     experiment=f'{args.experiment}/{name}')


def main() -> None:
    args = parse_args()
    if args.print_grid:
        for i, run in enumerate(GRIDS[args.grid]):
            print(i, run)
        return
    cfg = config_from_args(args)
    print('config:', dataclasses.asdict(cfg), flush=True)
    summary = train_pqn(cfg)
    print({k: summary[k] for k in ('total_env_steps', 'steps_per_s', 'guard_events', 'episode_end_counts')})


if __name__ == '__main__':
    main()

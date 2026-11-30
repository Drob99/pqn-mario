"""Command line for one PQN run (src/pqn.py), or one task of the step-03a smoke array.

Why: the Slurm array passes only an index; SMOKE_GRID maps it to a run, and this file is the one
place where that mapping lives, so `--print-grid` shows exactly what each task will do.
Runs log to runs/<experiment>/<name>/<seed>/.

  python scripts/train_pqn.py --array-index 3          # smoke task 3
  python scripts/train_pqn.py --print-grid             # show all tasks
  python scripts/train_pqn.py --name x --no-layernorm --total-env-steps 2000   # a custom run
"""
import argparse
import dataclasses

from src.pqn import PQNConfig, train_pqn

# Omar's decision (PROJECT_LOG 03a): reward_scale 1/15 x LayerNorm on/off x seeds 0, 1; plus scale 1.0, seed 0.
SMOKE_GRID = [
    {'name': 'ln_on_rs15', 'use_layernorm': True, 'reward_scale': 1 / 15, 'seed': 0},
    {'name': 'ln_off_rs15', 'use_layernorm': False, 'reward_scale': 1 / 15, 'seed': 0},
    {'name': 'ln_on_rs15', 'use_layernorm': True, 'reward_scale': 1 / 15, 'seed': 1},
    {'name': 'ln_off_rs15', 'use_layernorm': False, 'reward_scale': 1 / 15, 'seed': 1},
    {'name': 'ln_on_rs1', 'use_layernorm': True, 'reward_scale': 1.0, 'seed': 0},
    {'name': 'ln_off_rs1', 'use_layernorm': False, 'reward_scale': 1.0, 'seed': 0},
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--array-index', type=int, help='take name/use_layernorm/reward_scale/seed from SMOKE_GRID')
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
    run = (SMOKE_GRID[args.array_index] if args.array_index is not None else
           {'name': args.name, 'use_layernorm': not args.no_layernorm, 'reward_scale': args.reward_scale,
            'seed': args.seed})
    return PQNConfig(use_layernorm=run['use_layernorm'], reward_scale=run['reward_scale'], seed=run['seed'],
                     total_steps=args.total_env_steps, num_envs=args.num_envs,
                     experiment=f"{args.experiment}/{run['name']}")


def main() -> None:
    args = parse_args()
    if args.print_grid:
        for i, run in enumerate(SMOKE_GRID):
            print(i, run)
        return
    cfg = config_from_args(args)
    print('config:', dataclasses.asdict(cfg), flush=True)
    summary = train_pqn(cfg)
    print({k: summary[k] for k in ('total_env_steps', 'steps_per_s', 'guard_events', 'episode_end_counts')})


if __name__ == '__main__':
    main()

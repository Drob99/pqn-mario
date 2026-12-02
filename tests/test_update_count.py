"""Experiment C (preregistration §g): one rollout of 512 transitions gives exactly 4E optimizer steps.

Why: Experiment C compares E = 2, 4, 8 update epochs and plots S against optimizer updates computed as
(env steps / 512) x 4E. That formula is only true if PQNAgent.update really takes num_epochs x
num_minibatches steps and shows every transition once per epoch. Here we count both by watching the code
run (a wrapper around optimizer.step and around the network's forward), not by reading it.
CPU only, synthetic rollout, no Mario env. src/pqn.py is not changed.
Run: PYTHONPATH="starter:." python tests/test_update_count.py   (Windows: "starter;.")
"""
import torch

from scripts.train_pqn import CONFIGS
from src.pqn import PQNAgent, PQNConfig

STATE, ACTIONS = (4, 64, 84), 8
N_ENVS, T = 16, 32                      # one rollout: 16 envs x 32 steps = 512 transitions
B = N_ENVS * T
EXPECTED_STEPS = {'pqn_epochs2': 8, 'pqn_epochs4': 16, 'pqn_mario': 32}  # 4E for E = 2, 4, 8


def synthetic_rollout(seed: int) -> dict:
    """A flattened rollout, as train_pqn passes it to update: obs (512, 4, 64, 84) uint8, prev/actions (512,)
    int64, targets (512,) float. Each transition's index i is written into its first two pixels (i // 256,
    i % 256), so the network's input tells us which transitions a minibatch holds."""
    g = torch.Generator().manual_seed(seed)
    obs = torch.randint(0, 256, (B, *STATE), dtype=torch.uint8, generator=g)
    ids = torch.arange(B)
    obs[:, 0, 0, 0], obs[:, 0, 0, 1] = (ids // 256).to(torch.uint8), (ids % 256).to(torch.uint8)
    return {'obs': obs, 'prev': torch.randint(0, ACTIONS, (B,), generator=g),
            'actions': torch.randint(0, ACTIONS, (B,), generator=g), 'targets': torch.randn(B, generator=g)}


def ids_of(frames: torch.Tensor) -> torch.Tensor:
    """Inverse of the encoding in synthetic_rollout: (b, 4, 64, 84) -> (b,) transition indices."""
    return frames[:, 0, 0, 0].long() * 256 + frames[:, 0, 0, 1].long()


def run_one_update(config_name: str) -> tuple[int, list[torch.Tensor]]:
    """One PQNAgent.update on a synthetic rollout, with the real Experiment C config (on CPU).
    Returns (number of optimizer.step calls, the transition ids of each minibatch, in order)."""
    cfg = PQNConfig(**{**CONFIGS[config_name], 'device': 'cpu'})
    assert (cfg.num_envs, cfg.num_steps, cfg.num_minibatches) == (N_ENVS, T, 4), 'the 512 / 4 x 128 premise'
    torch.manual_seed(0)
    agent = PQNAgent(STATE, ACTIONS, cfg)

    steps, minibatches = 0, []
    real_step, real_forward = agent.optimizer.step, agent.net.forward

    def counting_step(*args, **kwargs):
        nonlocal steps
        steps += 1
        return real_step(*args, **kwargs)

    def recording_forward(frames, prev_action):
        minibatches.append(ids_of(frames))
        return real_forward(frames, prev_action)

    # Instance attributes shadow the methods, so only this agent is affected.
    agent.optimizer.step, agent.net.forward = counting_step, recording_forward
    r = synthetic_rollout(seed=0)
    agent.update(r['obs'], r['prev'], r['actions'], r['targets'])
    return steps, minibatches


def test_steps_and_coverage() -> None:
    """For E = 2, 4, 8: 4E optimizer steps; minibatches of 128; each epoch uses all 512 transitions once."""
    for name, expected in EXPECTED_STEPS.items():
        epochs = PQNConfig(**CONFIGS[name]).num_epochs
        steps, minibatches = run_one_update(name)
        assert steps == expected == 4 * epochs, (name, steps, expected)
        assert len(minibatches) == steps, 'update calls the network once per gradient step'
        assert all(len(mb) == B // 4 for mb in minibatches), [len(mb) for mb in minibatches]
        for e in range(epochs):
            epoch_ids = torch.cat(minibatches[4 * e: 4 * e + 4])
            assert torch.equal(epoch_ids.sort().values, torch.arange(B)), f'{name}: epoch {e} misses or repeats'
        print(f'  {name}: E = {epochs}, {steps} optimizer steps, {len(minibatches)} minibatches of 128, '
              f'each of {epochs} epochs covers all {B} transitions once')


def test_no_stored_rollout() -> None:
    """The agent keeps no data between update phases: its only state is config, shapes, network and optimizer.
    So the next update can only use the rollout train_pqn passes it, which is freshly collected each loop
    iteration (src/pqn.py train_pqn: collect_rollout, then agent.update on that rollout)."""
    agent = PQNAgent(STATE, ACTIONS, PQNConfig(**{**CONFIGS['pqn_mario'], 'device': 'cpu'}))
    assert set(vars(agent)) == {'cfg', 'state_dim', 'action_dim', 'net', 'optimizer'}, set(vars(agent))
    print('  PQNAgent holds no buffer: attributes are cfg, state_dim, action_dim, net, optimizer')


if __name__ == '__main__':
    for test in (test_steps_and_coverage, test_no_stored_rollout):
        test()
        print('passed', test.__name__)
    print('UPDATE_COUNT_TESTS_OK')

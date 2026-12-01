# Smoke models: four 1M-step Mario agents (CS224 project, step 07)

> **Warning: these are 1M-step SMOKE models, not final results.**
> - Each was trained for 1M env steps (one seed each, on 1-1 only), to compare candidate methods.
> - They are not tuned, not our submission, and not evidence of any method being better.
> - Two seeds per condition were too few to separate the methods (see results/smoke/SUMMARY.md).

## What is in this folder

| file | what it is | training run (repo) |
|---|---|---|
| `ddqn_scratch_s1.pt` | Starter DDQN from scratch (INIT=None, ε 1.0 → 0.05), seed 1, final | `runs/ddqn_ref/1`, job 56801440_2 |
| `ddqn_explorego_s0.pt` | Starter DDQN + Explore-Go (uniform-random exploration phase, K = 136; phase steps count in the 1M), seed 0, final | `runs/ddqn_explore_go/0`, job 56801440_0 |
| `pqn_explore_s1.pt` | PQN, LayerNorm, reward × 1/15, ε 1.0 → 0.05 over 300k ("v3"), seed 1, final | `runs/pqn_diag/v3_eps/1`, job 56801439_5 |
| `pqn_reuse_s0.pt` | PQN, LayerNorm, reward × 1/15, 8 epochs per rollout ("v1"), seed 0, final | `runs/pqn_diag/v1_reuse/0`, job 56801439_0 |
| `agent.py` | `load_policy(path)` → `.actions` / `.reset()` / `.act(obs)`; loads **all four** files, DDQN and PQN | copy of `submission/agent.py` |
| `pqn_net.py` | the Q-network that `agent.py` builds (starter network + optional LayerNorm) | copy of `src/pqn_net.py` |

All models:
- use the 8 `COURSE_MOVEMENT` actions;
- take the uint8 (4, 64, 84) observation;
- take the previous action as a network input.

## How to run

1. Copy `agent.py` and `pqn_net.py` into the starter folder, next to `verify.py`.
   - This replaces the starter's `agent.py`; keep a backup.
   - Ours also plays the DDQN models. For the two DDQN files you can instead keep the starter's
     `agent.py`: it gives the same result.
2. From the starter folder, in the course Python environment:

   ```
   python verify.py /path/to/ddqn_scratch_s1.pt
   python verify.py /path/to/ddqn_explorego_s0.pt
   python verify.py /path/to/pqn_explore_s1.pt
   python verify.py /path/to/pqn_reuse_s0.pt
   ```

   `pqn_net.py` imports `QBranch` from the starter's `ddqn.py`, so it must sit in the starter folder.

One game runs on the CPU and took 4–11 minutes here, with 6 games sharing 8 CPUs.

## verify.py outputs (run 2026-12-01 on Ibex, from a fresh copy of starter/ with agent.py + pqn_net.py, PYTHONPATH unset)

| file | STAGES CLEARED | GAME SCORE | starter's own agent.py |
|---|---|---|---|
| `ddqn_scratch_s1.pt` | 1 | 18800 | 1 / 18800 (same) |
| `ddqn_explorego_s0.pt` | 2 | 42250 | 2 / 42250 (same) |
| `pqn_explore_s1.pt` | 1 | 18800 | — (cannot load PQN) |
| `pqn_reuse_s0.pt` | 1 | 19850 | — (cannot load PQN) |

`verify.py` plays one greedy game from 1-1, and the emulator is deterministic, so the same file
always gives the same output. One game is one sample, not an average.

We also checked that `agent.py` gives the same Q-values as the original loaders on 64 random inputs
(max |ΔQ| = 0.0 for all four).

## 1-1 numbers from results/smoke

Sources:
- `results/smoke/overnight.md` and `results/smoke/SUMMARY.md`;
- evaluation: 20 episodes of 1-1 only at ε = 0.05 (`eval_validation.json`);
- training: the episodes the run itself played.

| file | first 1-1 clear in training (env steps) | 1-1 clear share, last 100k training steps | eval on 1-1: mean max_x ± std, completion | greedy game from 1-1 |
|---|---|---|---|---|
| `ddqn_scratch_s1.pt` | 105,424 | 0.78 | 2,745.7 ± 550.9, 0.60 | clears 1-1 |
| `ddqn_explorego_s0.pt` | — (episodes start mid-level after the phase) | — | 2,458.6 ± 761.7, 0.50 | clears 1-1 (verify: 2 stages) |
| `pqn_explore_s1.pt` | 160,096 | 0.44 | not evaluated | clears 1-1 |
| `pqn_reuse_s0.pt` | 545,344 | 0.22 | not evaluated | clears 1-1 |

For comparison, the plain-DDQN seeds clear 1-1 in 0.78–0.81 of their last-100k training episodes.

## sha256

```
39d2e885370d0dfe35e41619deb46e5b0163cd803aa1bae5563330014db0cd44  ddqn_scratch_s1.pt
cb097045c8639c6491d3bbe14ea9937d779b346265ac6a5a7eb6930884d16ad5  ddqn_explorego_s0.pt
698e1f16b8b660b6d4ba5e3dee2c60c216d5a87881ce44f698b8d880cae51d56  pqn_explore_s1.pt
814df33b9cac1fdcc9e3fe6ead496cd019534556ccfb66de0f2fd9ae70aead2a  pqn_reuse_s0.pt
0bab07bb8ea42ebec13f461a440dfb5d52ad1a617e50b29eb8a1001220327692  agent.py
0979b798d2443a61d9adbd4f4a76a8f7193e347c13b8081f529c8b6c7baa4646  pqn_net.py
```

Check with `sha256sum -c` after saving these lines to a file, or compare with `sha256sum *.pt *.py`.

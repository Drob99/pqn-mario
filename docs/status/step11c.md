STATUS REPORT — step11c
Goal of this step:
  Answer the open theory-audit rows; pre-register §k for a supplementary DDQN baseline with gamma 0.99 (ddqn_g099);
  add the config through the cand5m_ddqn mechanism with a gamma-only test; sbatch + 2k smoke; ask before submitting.

What I built:
  docs/theory_audit.md        "Open rows, answered": RAdam vs our Adam (stated deviation); eps not in Table 5;
                              LR_LINEAR_DECAY False (matches); "Peng's" is our name; authors' episodic_life True
  docs/preregistration.md     §k appended (5adc884, before code/runs; +31/-0, §a-§j untouched)
  scripts/ddqn_ref.py         configure_starter(..., gamma=None) + --gamma (None = starter 0.9)
  tests/test_ddqn_gamma.py    g099 differs from official only in gamma; gamma=None == recorded cand5m_ddqn config
  slurm/ddqn_g099.sbatch      copy of cand5m_ddqn.sbatch: job name, output dir, --experiment ddqn_g099 --gamma 0.99
  PROJECT_LOG.md, docs/walkthroughs/step11c.md, this report

How I verified it:
  purejaxql at 47af6d7 (raw.githubusercontent.com): pqn_atari.yaml l.14 LR_LINEAR_DECAY: False; l.20-21
    ENV_KWARGS episodic_life: True ("lost life -> done"); pqn_atari.py l.129 passes ENV_KWARGS; l.181 lr; l.196 optax.radam
  git diff HEAD~1 -- docs/preregistration.md: 31 insertions, 0 deletions
  python tests/test_ddqn_gamma.py -> DDQN_GAMMA_TESTS_OK; tests/test_ln_placement.py -> LN_PLACEMENT_TESTS_OK;
    scripts/test_pqn.py -> PQN_TESTS_OK
  diff of non-comment lines vs cand5m_ddqn.sbatch: job-name, output, command (--experiment ddqn_g099 --gamma 0.99)
  python scripts/ddqn_ref.py --total-env-steps 2000 --seed 2 --experiment check11c_g099 --gamma 0.99 ->
    2,000 steps, config gamma 0.99 (rest identical), git_commit 5adc884, final.pt + episodes.csv, 0 guard events;
    deleted afterwards
  git diff --stat 0caf77d -- starter/ -> empty

Results / measurements:
  Submitted 2026-12-02 18:17:45, job 56941287 (array 0-2, PD at submission). Estimated: cand5m_ddqn took 10.63-11.16 h (124-131 steps/s); if started at
  ~17:55 on 2 Dec, ends ~04:30-05:10 on Thu 3 Dec; 24 h limit -> latest ~17:55 Thu 3 Dec. 3 GPUs, <= 72 GPU-h.
  Variation 2 (56936209): at 17:51, 5 of 6 tasks done, task 5 running.

Expected vs. observed (verdicts):
  No results. Prediction (§k): PQN's S stays above ddqn_g099's; if not, §4 must call the gap a gamma effect.

Surprises / risks:
  - The 2k smoke does not reach learning (starts at 5,000), so no gamma-dependent update ran in the smoke.
  - The held-out evaluation of ddqn_g099 (final checkpoints) needs the runs done by Thursday's evaluation (~15:30).
    At the slowest DDQN speed seen (124 steps/s) they finish ~11.2 h after start.

Questions for Omar:
  None (submission approved and done).

Suggested next step: after approval, submit and record the job id; then step 12.
Walkthrough:             docs/walkthroughs/step11c.md

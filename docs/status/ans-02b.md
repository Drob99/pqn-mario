STATUS REPORT — ans-02b
Goal of this step:       Test that one rollout of 512 transitions gives exactly 4E optimizer steps (Experiment C), without changing src/pqn.py.
What I built:            tests/test_update_count.py (2 tests, CPU, synthetic rollout); docs/walkthroughs/ans-02b.md (with the update-phase shapes).
How I verified it:
  PYTHONPATH="starter;." .venv/Scripts/python tests/test_update_count.py   (8.6 s)
    pqn_epochs2: E = 2, 8 optimizer steps, 8 minibatches of 128, each of 2 epochs covers all 512 transitions once
    pqn_epochs4: E = 4, 16 optimizer steps, 16 minibatches of 128, each of 4 epochs covers all 512 transitions once
    pqn_mario: E = 8, 32 optimizer steps, 32 minibatches of 128, each of 8 epochs covers all 512 transitions once
    PQNAgent holds no buffer: attributes are cfg, state_dim, action_dim, net, optimizer
    UPDATE_COUNT_TESTS_OK
  Negative check: num_epochs = 3 set on pqn_epochs2 in memory -> AssertionError ('pqn_epochs2', 12, 8)
  git diff --stat 0caf77d -- starter/  -> empty;  src/pqn.py unchanged
Results / measurements:  Optimizer steps per rollout = 4E holds for E = 2, 4, 8; every transition is used once per epoch (E times per rollout).
Expected vs. observed:   Expected 8 / 16 / 32 (prereg §g, step 09b); observed 8 / 16 / 32. The updates axis (env steps / 512) x 4E is correct.
Surprises / risks:
  - "New rollout each phase" is argued, not run: train_pqn builds the Mario env internally. The test checks that the agent stores no data.
  - Environment: .venv rebuilt on Python 3.13.17 (now matching the pin), with the course nes_py win_amd64 wheel, so src.pqn imports for real.
Questions for Omar:      None.
Suggested next step:     ans-02, the figure pipeline (PR due Wed 18:00).
Walkthrough:             docs/walkthroughs/ans-02b.md

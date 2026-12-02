STATUS REPORT — step11b
Goal of this step:
  Read-only audit of the theory check's "verify" rows from our code (file:line), authors' code only where already
  cited; descriptive ddqn vs pqn numbers (no verdict); docs/theory_audit.md.

What I built:
  docs/theory_audit.md         one row per item: value, file:line, matches paper / code / neither; descriptive table
  PROJECT_LOG.md               step11b entry
  docs/walkthroughs/step11b.md how each answer was found
  No code changed.

How I verified it:
  Line numbers re-read with sed after writing (two DDQN refs corrected: loss 347, clip 350).
  torch 2.14.1: Adam defaults eps = 1e-08; SmoothL1Loss beta = 1.0; LayerNorm elementwise_affine True.
  grep scheduler in src/ scripts/ starter/ -> only the test comment (no scheduler).
  runs/cand5m_ddqn/0/summary.json config: gamma 0.9, lr 0.00025, batch 32, buffer 30000, min 5000, sync 2000,
    eps 1.0 -> 0.05 (0.99999), grad_clip 10.
  Descriptive: scratchpad script with scripts/analyse_cand5m.py LAST/per_window on results/data/*.csv.gz;
    pqn S equals Ans's independent values (1.2404 / 1.2826 / 1.2706).
  git diff --stat 0caf77d -- starter/ -> empty

Results / measurements:
  1. PQN optimizer: Adam (src/pqn.py:91), eps 1e-8 default, lr 2.5e-4 (src/pqn.py:36), no lr decay; clip 10.
  2. LayerNorm: affine on, eps 1e-6 (src/pqn_net.py:22, 62); convs: per pixel over 64 channels (:13-25, 49-51);
     dense: over 512 (:62); none on output (:63).
  3. DDQN (cand5m_ddqn): gamma 0.9; Adam lr 2.5e-4; hard target sync every 2,000 updates; Double-DQN target;
     SmoothL1 (beta 1); clip 10; eps max(0.05, 0.99999^step), floor at step 299,572.
  4. λ-returns (src/pqn.py:63-82): never cut (Peng's); rollout end bootstraps max Q(s_T) (:76); terminal no
     bootstrap (:80); 2-1 truncation bootstrapped from the real final obs, lam = 0 there (:78); targets detached
     (max_q under no_grad, :101-104).
  5. Lost life terminal in training for PQN (src/pqn.py:141-145) and DDQN (starter/train.py:56-58); held-out
     one_stage episode ends at flag or first death (starter/mario_env.py:51; preregistration §d).
  6. Descriptive (no verdict), last 500k, 08a definitions:
       seed        ddqn S / share / wall           pqn S / share / wall
       0           0.7756 / 0.6863 / 10.63 h       1.2404 / 0.9450 / 1.39 h
       1           0.8014 / 0.7239 / 11.16 h       1.2826 / 0.9250 / 1.35 h
       2           0.8367 / 0.7475 / 11.07 h       1.2706 / 0.9354 / 1.61 h
     means: ddqn S 0.8046, share 0.7192; pqn S 1.2646, share 0.9352.

Expected vs. observed (verdicts):
  No verdicts (no criterion exists). Matches recorded paper/authors' values where recorded; deviation documented
  (2-1 truncation bootstrapping vs authors' done-as-terminal).

Surprises / risks:
  - The PQN PDF cannot be read on Ibex (no pdftotext/pdftoppm/PDF library). Three rows remain for the Mac:
    Table 5 optimizer (Adam vs RAdam), eps and lr decay; "Peng's Q(λ)" naming; authors' lost-life handling.
    If the paper uses RAdam or lr annealing, that is a deviation to add to Claims vs. reality.
  - Wall-clock compares mixed node types (A100/V100) and 1 vs 16 envs.

Questions for Omar:
  1. Please read Table 5 / Appendix E on your Mac for the three open rows; I will add them to theory_audit.md.

Suggested next step: step 12 (agent.py placement fix; final export incl. var_lnplace after 56936209).
Walkthrough:             docs/walkthroughs/step11b.md

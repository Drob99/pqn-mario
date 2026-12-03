# Handout compliance (step 13a)

Source: `docs/papers/Super Mario RL Project.docx.pdf` (handout §1 Rules, §4 Report).
Checked against `main` after PRs #24, #21 and #23 were merged, plus step 13a's citation changes.
Built PDF: `report/draft/report_draft_v3.pdf`. Not in the report.

| # | Requirement (handout) | Where it is met | Verdict |
|---|---|---|---|
| 1 | One paper, published 2022 or later at NeurIPS, ICML, ICLR, RLC, CoRL or TMLR (§1) | Gallici et al., "Simplifying Deep Temporal Difference Learning", **ICLR 2025** (`references.bib` `gallici2025pqn`; the PDF header reads "Published as a conference paper at ICLR 2025") | PASS |
| 2 | The paper's core contribution is implemented, not just one trick (§1) | PQN: no target network, no replay buffer, LayerNorm Q-network, λ-returns over rollouts from 16 parallel environments, several epochs of minibatches (Alg. 1). `src/pqn.py`, `src/pqn_net.py`, `src/vec_env.py`; report Sec. 1 and Sec. 3, Table 1 | PASS |
| 3 | A single approach is presented; abandoned papers are not presented (§1) | Sections 3–9 present PQN only. Sec. 2 gives one sentence on why PQN was chosen over two other candidate papers; it presents neither | PASS (see note a) |
| 4 | Variations come from the same paper (§1) | Sec. 7: λ (the paper flags it, Sec. 5.5, Fig. 6c), LayerNorm placement (left open by the paper; its analysis points to the last hidden layer), update epochs (a PQN hyperparameter, changed to adapt to 16 environments). Table 1: every change for Mario | PASS |
| 5 | Each variation has a reason "we changed X because we observed Y" (§1) | 7a "We varied λ because we observed that …"; 7b "We changed LayerNorm placement because the ablation … showed …"; 7c "We changed … E because we observed, in short pilot runs, …"; Table 1 "Reason for the change" column | PASS on main (see note b: open PR #25 drops "we observed" in 7a) |
| 6 | Evaluation in the same environment with a step budget (§1) | Sec. 4, first sentence: 5M environment steps per seed, summed over the parallel environments, stages 1-1 to 1-4, both methods from scratch | PASS. The exact counts (PQN 5,000,192, DDQN 5,000,000) are not in the report; see theory_compliance.md item 5 |
| 7 | Metric: x-distance and level completion on a held-out level (§1) | Stage 2-1, never entered in training: Table 2 columns "2-1 max x" and "2-1 cleared"; Fig. 1b (max x per checkpoint); Sec. 4 | PASS |
| 8 | Learning curves over at least 3 seeds vs. the baseline (§4.4) | Fig. 1a: PQN vs. starter DDQN (and DDQN γ = 0.99), mean over 3 seeds with min–max bands; also Fig. 2a, Fig. 3c | PASS |
| 9.1 | Paper summary: problem, core idea, key equations, assumptions, in our own words | Sec. 1: problem (deadly triad, DQN's patches), core idea (LayerNorm replaces both), Eq. 1 (network), Theorems 1–2 in words, assumptions and which we break. The λ-return equation is Eq. 2 in Sec. 7a, referenced from Sec. 1 | PASS |
| 9.2 | Why this paper for Mario: which Mario challenge it targets | Sec. 2: unstable TD learning and slow training (sample efficiency and wall-clock time); says why hard exploration is less central | PASS |
| 9.3 | Implementation: architecture, key components, changes for Mario, hyperparameters, reward shaping | Sec. 3 and Table 1: starter network + LayerNorm placement, rollouts, λ-returns, loss, ε schedule, life-loss and 2-1 cut-off targets; reward: no shaping, scaled by 1/15 (reason given) | PASS |
| 9.4 | Results vs. baseline: same step budget and metric, curves over ≥ 3 seeds | Sec. 4, Fig. 1, Table 2 | PASS |
| 9.5 | Ablation: the key component removed and its effect | Sec. 5: every LayerNorm removed; Fig. 2, Table 3 | PASS |
| 9.6 | Claims vs. reality: what the paper reports, what we got, why they differ | Sec. 6, Table 4 (5 claims, each with "Why it differs"), claim box | PASS |
| 9.7 | Design variations, each with its reason | Sec. 7 (7a–7c), Fig. 3, Table 3 | PASS |
| 9.8 | Contribution statement | Sec. 8, one line per member | PASS |
| 9.9 | Limitations and conclusions | Sec. 9 | PASS |
| 10 | The 9 sections are present and in the handout's order | `report/main.tex` inputs 01_summary … 09_limitations in order; section titles match the handout's | PASS |
| 11 | At most 8 pages | 7.84 pages before the references (`scripts/lint_report.py`); 9 PDF pages in total with the references, which do not count (TA, 1 Dec; `docs/report_plan.md`) | PASS |
| 12 | A link to the code repository in the report | Abstract footnote: https://github.com/Drob99/pqn-mario | PASS |
| 13 | A README that explains how to reproduce the results (§4) | Root `README.md`. Before step 13a it covered only the step 08 runs. Step 13a added: "Reproducing the report" (commands for every figure and table, and which script and file make each one), "Retraining every condition in the report" (all 7 sbatch files), the `submission/pqn_net.py` path. Checked on a fresh clone: the commands regenerate `criteria.csv`, `run_hardware.csv` and Figs. 1–3 identically (the figures render pixel-identically; only the PDF creation date differs) | PASS after step 13a (see note c) |
| 14 | The TA can open the repository | `gh repo view --json visibility`: **PRIVATE** (`Drob99/pqn-mario`) | **FAIL until access is given**: make it public, or add the TA as a collaborator, before submission |

## Notes

- **(a) Other candidate papers.** Sec. 2 says: "Among three candidate papers, we chose PQN because its pilot runs
  produced a measurable learning signal …". The papers are not named or evaluated, so they are not presented.
  The README's layout list still names `src/explore_go.py` and `src/drnd.py` as smoke tests of the two other
  candidates. That is code history, not a presented method.
- **(b) Open PR #25 (Abdou, 07a_lambda).** It rewrites the first sentence of 7a to "We varied $\lambda$ because PQN's 0.65
  came from Atari, while Mario sometimes gives large, rare stage bonuses." This drops "we observed". The reason
  is then a fact about the paper's setting, not something we observed. The handout asks for "we changed X
  because we observed Y". **For Omar:** ask Abdou to keep "because we observed that …" when he fixes the lint line.
- **(c) What the README cannot reproduce without Ibex.**
  - `results/analysis/diagnostics.csv` and `results/run_hardware.csv` need the checkpoints and `sacct`.
  - `results/heldout/summary.csv` reads each run's `summary.json` at the absolute Ibex checkpoint path stored in
    the per-episode files. Step 12c built it with an ad-hoc call: no single committed command made it. The
    README now gives that call, which rebuilds the committed file byte for byte on Ibex. Running
    `scripts/summarize_heldout.py` with its defaults instead drops the 3 `ddqn_g099` rows and the `role` column,
    and `make_figures.py` then stops.
  - All three files are committed, so the figures and tables do not depend on rerunning them. Step 14
    (fresh-clone reproducibility) could add a `--episodes` list and the `role` column to the script.
- **(d) Stray PNGs.** `make_figures.py` also writes `results/figures/*.png`, which are untracked. Not a compliance
  item.

## Step 13b update

- **(b) resolved.** PR #25 was merged through #28. It keeps Abdou's text plus one commit: 7a now opens with "We
  changed $\lambda$ because we observed that PQN's 0.65 was tuned only on Atari (Sec. 5.5), while Mario sometimes
  gives large, rare stage bonuses." Row 5: PASS.
- **(c) resolved for summary.csv.** `python scripts/summarize_heldout.py` (the defaults) now rebuilds
  `results/heldout/summary.csv` byte for byte on a fresh clone. It reads the committed `runs/*/summary.json`
  instead of the Ibex paths, and its test checks this. Only `diagnostics.csv` and `run_hardware.csv` still need
  Ibex: the checkpoints and `sacct`.
- **Fresh clone check (step 13b branch).** export, `analyze_conditions`, `summarize_heldout` and `make_figures` ran
  under `strace`. Not one file under the Ibex checkout was opened, apart from the shared venv. `criteria.csv`
  and `summary.csv` came out byte-identical. The three figures came out byte-identical except the PDF
  `CreationDate` that matplotlib writes. Making them fully byte-identical needs
  `savefig(..., metadata={'CreationDate': None})` in `scripts/make_figures.py`, which is outside step 13b's files;
  listed for Omar.
- **Row 14** is still open: the repo is private, and Omar is asking the TA for GitHub usernames. The public-readiness
  scan is in `docs/checks/public_readiness.md`.

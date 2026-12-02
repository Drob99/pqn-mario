# ans-03: the claims table (Table 3, report/tables/claims.tex)

## Big picture

§6 "Claims vs. reality" is 25% of the grade. Its core is a table that sets, for each of 8 paper claims:
- what the paper says, with its section;
- what we measured, with evidence that can be checked in the repo;
- why we think the two differ.

The table is handwritten. Every row carries a LaTeX comment that names the repo file or step behind each
number, so a TA, or Omar, can check it. The §6 prose that explains each row comes in ans-05.

## How each row was checked

**The paper side.** It was checked against arXiv 2407.04811 **v6** (HTML, read 2026-12-02), not against
memory or the task file. Three rows changed after this check:
- **Row 3.** The paper's divergence evidence (§5.1, Fig. 5a) is **Baird's counterexample**, an MDP built to
  make TD diverge. It is not Atari. Fig. 6a is an Atari score ablation, not a divergence plot. So the row
  cites §3.2 and §5.1/Fig. 5a, and the "why" column can name the difference directly.
- **Row 5.** Reward clipping does not appear in the paper text. It is in the authors' config
  (`reward_clip: True`, `pqn_atari.yaml` line 22, as logged in the step 03a decisions). The row says
  "authors' code, not the paper text".
- **Row 7.** The paper never says "LayerNorm on the final layer only is enough". Its theory (§3.2,
  Theorem 2) puts LayerNorm before the last linear layer and says "only the final layer weights affect the
  stability". The row states that claim and no more. Selim's variation 2 tests whether it holds in
  practice.

**The "ours" side.** Each number traces to the repo:

| row | number | source |
|---|---|---|
| 1 | 5.5–11× | PQN 864–1,030 env steps/s at E = 8 and 5M (`runs/cand5m_pqn/ln_on/*/summary.json`); up to 1,402 at E = 2 and 1M (step 03b). DDQN 128–131 (`runs/ddqn_ref/*/summary.json`) or 155.8 (step 02a). 864 / 155.8 = 5.5; 1,402 / 128 = 11.0 |
| 2 | 0 vs. 80% | `results/smoke/SUMMARY.md` §1: last-100k 1-1 clear share 0 / 0 for the Table-5 schedule vs. 0.81 / 0.78 for DDQN |
| 3 | S 1.26 vs 0.86; max\|Q\| ≈ 1,400 | step 08a (PROJECT_LOG): max\|Q\| raw 1,361–1,465 in all 6 runs; step 07b stress test without clipping |
| 4 | no visible difference | step 07b: median pre-clip norm 12–30 with and without clipping; no divergence |
| 5 | scale 1/15; every update clipped at scale 1 | `summary.json` configs; step 03b (gradient norm 10³–10⁴ at scale 1.0) |
| 8 | 1,792 vs 1,085–1,402 / 760 | `results/smoke/cost_table.md`; step 03b. 1 − 1,402/1,792 = 22%, 1 − 1,085/1,792 = 39%, 1 − 760/1,792 = 58% |

**Rows 6 and 7 are "pending"**, as the step prompt asks, until Abdou's `criteria.csv` exists. Abdou's
branch already holds `lambda_sweep_verdicts.csv`, but it is not merged, and the table must cite the final
file.

## The "why" column: claims vs. guesses

Following the writing guide's "calibrated hedging", measured facts are stated plainly, and explanations we
have not tested use "likely":
- **Row 1**: the paper names vectorized environments on the GPU (§2.3, §4.1). Ours run on the CPU. This is
  a fact about the setup, not a guess.
- **Row 2**: the ε reason comes from the step 06b diagnostic: the base config decays ε to 0.001 within 100k
  steps, before any clear, and a slower decay helped. The budget gap is a fact.
- **Row 3**: "likely stays in a stable regime" is a hypothesis. Abdou's `diagnostics.csv` may support or
  weaken it.
- **Row 4**: the Adam argument is a hypothesis. Adam divides each step by a running estimate of the
  gradient's size, so multiplying a gradient by a constant mostly cancels out.
- **Row 5**: positive scaling multiplies every return by the same constant, so the argmax over actions does
  not change. Clipping changes rewards non-uniformly, and the +500 stage bonus becomes +1.
- **Row 8**: the missed costs are listed in PROJECT_LOG step 03a-3 ("Claims vs. reality (step 02b cost
  model)").

## Size

The report builds without errors (`latexmk`, MiKTeX), and the table takes about 0.55 page. Filling rows
6–7 will likely push it slightly past 0.6. That can be fixed in ans-05 by shortening wording, never by
shrinking the font (writing guide).

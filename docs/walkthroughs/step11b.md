# Step 11b: implementation audit against the paper

## Big picture

In the TA interview Omar has to say exactly what our PQN and DDQN do and where that differs from the paper.
His theory check (a PDF on his Mac) has rows marked "verify". This step answers each row from the code,
with a file:line a reader can open, and puts all answers in one table: `docs/theory_audit.md`. No code
changed.

## How each answer was found

- **Optimizer and lr.**
  - `src/pqn.py:91` constructs `torch.optim.Adam` with only `lr`, so eps is PyTorch's default. That
    default was printed from the installed torch (1e-08) rather than remembered.
  - "No lr decay" is a search result: no `scheduler` appears in `src/`, `scripts/` or `starter/`. The
    budget-independence test from step 07c (`scripts/test_pqn.py:167`) also asserts the lr is unchanged
    after updates.
- **LayerNorm.**
  - `nn.LayerNorm`'s default is a learned scale and bias. The step 11 smoke run printed
    `elementwise_affine=True, bias=True`.
  - In the convs, `ChannelLayerNorm` moves channels to the last axis, so `LayerNorm(64)` normalizes the 64
    channel values *at each pixel* separately. That is what flax does on channels-last tensors, as cited in
    the code.
- **DDQN.** Values come from the config the run actually recorded (`runs/cand5m_ddqn/0/summary.json`) and
  from the starter functions that use them: Double-DQN target, SmoothL1 loss, hard target sync.
- **λ-returns.** Read `lambda_returns` line by line:
  - every step mixes the chained return with `max_a Q(s_{t+1})`, with no test of whether a_t was greedy, so
    the trace is never cut (Peng's, not Watkins');
  - the rollout end bootstraps from `next_q_max[-1]`;
  - a terminal zeroes the bootstrap;
  - a truncation switches `chained` to the one-step value;
  - `max_q` has `@torch.no_grad()`, so the targets are constants for the loss.
- **Lost life.** `transition_flags` ORs `life_lost` into `terminal` (PQN), and `starter/train.py:58` does
  the same for DDQN. The held-out env is `one_stage=True`, whose docstring says the episode ends at the flag
  or the first death.
- **Descriptive numbers.** A one-off script imports `LAST` and `per_window` from
  `scripts/analyse_cand5m.py`, so S and the clear share use exactly the 08a definitions. It reads the
  exported `results/data` files.
  - The pqn S values equal those Ans reproduced (1.2404 / 1.2826 / 1.2706), an independent check.
  - No criterion exists for ddqn vs pqn, so the table states numbers and caveats, no verdict.

## What could not be checked here

The PQN paper PDF cannot be rendered or text-extracted on Ibex (no poppler, no PDF library), and the
authors' code is cited only where the repo already cited it. Three rows are listed at the end of the audit
for Omar to read on his Mac.

# Step 12a walkthrough: submission fixed, held-out run once, merge round

The order matters in this step. The submission had to be fixed (Part A) before anything touched stage 2-1.
The held-out evaluation (Part B) runs once and chooses nothing. The merge round (Part C) runs whether or
not A succeeded. Each part lives on its own branch and PR; every merge was tested on its merge result.

## Part A: why two LN-ablation rows

The 07c rule for the LN ablation went through two commits. The timeline (2026-12-01, +03:00):

| time     | event |
|----------|-------|
| 11:25:23 | bd48de8: final ablation criterion pre-registered = 1-1 clear share, last 500k (mean of 5 × 100k windows) |
| 11:25:29 | 5M candidate grid submitted |
| 11:26:18 | first 5M task (task 0) starts |
| 11:26:29 | 519e202: submission recorded |
| 11:30:29 | f3a7998: criterion amended to S (stages cleared per episode, last 500k), "before any cand5m result" |
| 11:33:45 | tasks 1–5 start |
| 12:50:11 | the first task ends: the first possible result |

So bd48de8 was committed before every run started. f3a7998 came 4 minutes after the first run started,
but before any result existed. Omar's decision: report both. `ablation_ln` (bd48de8, clear share) is
the primary row for §5. `ablation_ln_S` (f3a7998, S) is reported next to it, with the timing stated in
its `prereg_section`. A new `metric` column says which number the S_* columns hold. On the current data
both rows say "LN-on > LN-off" (clear share +0.129, S +0.403; all 3 pairs ordered, (b) holds).

The new test builds a case where the two rules disagree: S 2 vs 1 but both arms clear 1-1 in every window,
so the clear share is 1 vs 1. The S row holds; the clear-share row does not. This shows that the two rows
really read different numbers.

Ans reported (N7) that `write_csv` crashed on Windows on 'λ'. I first reproduced it on Ibex with a
non-UTF-8 locale (ISO-8859-15): the old function raises `UnicodeEncodeError`. With `encoding='utf-8'`
on every read and write it passes.

## Part A: the submission loader

`submission/agent.py` used to build the network from `use_layernorm` alone. A checkpoint trained with LN
only on the dense layer (ln_dense) or only on the convolutions (ln_conv) would then get the wrong network
(LN everywhere), and `load_state_dict` would fail, or worse, load into the wrong layers. Now every
architecture field comes from the checkpoint's own `agent_cfg`. The only inference is for files written
before `placement` existed: there `use_layernorm` alone decided the network, exactly as `src/pqn_net` does.

The test loads all 33 PQN finals strictly. It checks that the Q-values on 8 fixed observations equal those
of the training code's own loader: they match exactly (max |dQ| = 0). It also checks that a checkpoint
whose saved placement was changed to the wrong one fails to load.

Rule §a then picks seed 1 (S 1.2826, the highest of 1.2404 / 1.2826 / 1.2706). Its `final.pt` is now
`submission/final.pt`. The interface check rebuilt the grader's folder (starter files plus our `agent.py`
and `pqn_net.py`). It imported `agent` the way `verify.py` does, called `act` on a blank observation and
played 100 steps of 1-1. 2-1 was never touched in Part A.

## Part B: the held-out run, and why it ran twice

The eval used `scripts/eval_heldout.py` and §d / §j as written: 150 checkpoints × 10 episodes plus 10
random episodes. One 1-1 episode alone ran at about 200 steps/s, so 8 parallel workers should have taken
well under an hour.

Attempt 1 ran at about 2 steps/s. Each worker started its own thread pool (about 15 threads), and 8 of
them on 8 CPUs gave load 63, so the processes spent their time fighting over the CPUs. After 1 h 50 min
only 200 of 1,510 episodes were done. Omar stopped it. Before anyone had looked at a held-out number, he
decided that the rerun is the official evaluation.

Attempt 2 changed only the thread count (one per worker; set by a small wrapper that runs the unchanged
script). It finished in under 12 minutes. It was committed first. Only then did I open attempt 1's
finished tasks (pqn_noln and pqn_lambda0, all seeds): all 60 episodes are identical to attempt 2. The
evaluation is deterministic, and the thread count changed only the speed.

`eval_heldout.py --summarize` averages over seeds, and the report must not. So `scripts/summarize_heldout.py`
writes one row per (condition, seed, checkpoint) from the per-episode file, and nothing else. It is tested
on a hand-made file.

No checkpoint completes 2-1 in any episode. These numbers are reported, and nothing is chosen from them.

`verify.py` ran once, as the README says, in a copy of the starter folder holding our files. It cleared
2 stages with game score 40050. That run needs `pqn_net.py` next to `agent.py`; `submission/` does not
contain it yet (see the status report, risk 1).

## Part C: replications next to, not instead of, the official runs

Abdou's and Muhammet's λ-sweep runs used the same paths as the official runs (`results/data/var_lambda/...`,
`runs/var_lambda/...`). Merging them as they were would have replaced official data. Their commits were
cherry-picked first, so authorship stays theirs. Then one commit of mine moved their files under
`results/replication/<name>/` (same subpaths, as for Selim) and put main's official files back. Each final
diff touches only `results/replication/<name>/**`, and every moved file is byte-identical to theirs.

PR #9 could not be merged through GitHub. After #8 was merged, #9 and main have two merge bases, and
GitHub's check reports a conflict that git itself resolves cleanly. Pushing my own tested merge to main
was refused, so #9 has a comment asking Ans to merge main into his branch. The next round merges it.

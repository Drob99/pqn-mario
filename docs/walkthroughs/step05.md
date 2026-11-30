# Step 05 walkthrough: Explore-Go's exploration phase on Mario (no learning)

## Big picture

Explore-Go (§4, Algorithm 1 in App. H) changes one thing about training: **where episodes start**.
- At every reset, the agent first follows a *pure-exploration policy* for k steps, with
  k ~ Uniform{0..K}. The state reached becomes the episode's start state.
- The learner trains only on what happens *after* that phase. The phase's transitions have poor
  value targets (§3.3), and App. D shows that adding them to the replay buffer hurts.

The paper's claim is about **generalisation to unreachable contexts**: start states and goals never
seen in training. This step tests only the **precondition**: does the phase produce start states
that plain resets don't, at a step cost we can afford? If it doesn't, the method has nothing to work
with on Mario. Whether it then generalises is a training question for later.

**Which pure-exploration policy the paper uses with each base algorithm:**

| base algorithm | environment | pure-exploration policy | where |
|---|---|---|---|
| PPO | illustrative CMDP | uniform random (ε = 1) | App. F.1 |
| DQN | Four Rooms | argmax_a U(s, a): the DQN's own intrinsic-reward Q-head (global × episodic counts); nothing extra to train | §5.1, App. F.2 |
| PPO | Four Rooms | a separate PPO agent trained in parallel on the phase data, intrinsic reward only (β_pure = 0.1) | §4, App. F.2, Table 5, Algorithm 2 |
| APPO | ViZDoom My Way Home | a separate E3B agent (elliptical episodic bonus) trained in parallel | §5.3, App. F.3 |
| SAC / RAD | DeepMind Control | uniform random (ε = 1): "DMC can be explored sufficiently with ε-greedy" | App. C |

**K in the paper:**
- 8 for a 20-step timeout (App. F.1), a ratio of 0.40;
- 50 for 100 (Four Rooms, Table 5; searched over {25, 50, 100}), a ratio of 0.50;
- 200 for 525 (ViZDoom, F.3: "slightly less than half"), a ratio of 0.38.

So "K ≈ 0.4 × episode limit" holds roughly, within 0.38–0.5. Mario has no timeout here, so we use
the p95 random-play length: 0.4 × 341 = 136, as in step 02b. We also try 50 and 300.

## `src/explore_go.py`

- **The phase runs inside `reset()`.** The learner's loop calls `env.reset()` and simply gets back
  the post-phase state as its start state. Phase transitions never reach the learner, which is
  exactly what Algorithm 1 does (only post-phase transitions are added to D). They are still
  counted: `info['explore_go']['phase_steps']` reports them, because under our accounting they
  count towards the step budget B (Omar's decision, step 02b).
- **Previous action:** the agent's previous action at its start state is 0 (NOOP), as at any
  episode start. The wrapper doesn't track it; the learner resets it on `reset()`, as it already
  does.
- **Failed phases (our rule, not in the paper).** In the paper's environments a random walk rarely
  ends the episode early. In Mario it often does. If a phase step loses a life, is stall-killed,
  ends the game or hits the 2-1 guard, the phase is **discarded**: reset, redraw k, try again. The
  discarded steps still count. `phase_end_cause` labels the reason with the same names as
  `src/pqn.py`'s `EpisodeLog`, plus `life_lost`.
  - Why discard on a lost life rather than continue: a start state after a death would put the agent
    at the stage start with fewer lives. That isn't a new context, just a worse one.
- **Wrapping order:** `ExploreGo(HeldOutGuard(LifeInfo(make_env(...))))`. `LifeInfo` supplies
  `life_lost`, and the guard keeps the phase out of 2-1. Nothing in starter/ or in the env modules
  changes.
- **The policies:**
  - `uniform_policy`: ε = 1 over the 8 starter actions. 4 of the 8 hold "right", so it presses right
    half the time.
  - `right_biased_policy`, **our adaptation to Mario, not in the paper**: the 4 right actions get 3×
    the weight, so P(right) = 0.75. Mario's progress is to the right, and the shaped env kills an
    episode after 15 steps without x progress, so an unbiased random walk mostly stalls near the
    start.

## `scripts/bench_explore_go.py`

- `run_config(policy, K)` makes 500 starts from 1-1, in the shaped env (as in training). For each
  start it records:
  - the start x and stage;
  - the phase steps (incl. discarded attempts);
  - the discard causes.

  Then an **untrained agent** (uniform random, like ε = 1 at the start of training) plays the
  episode out. That gives a measured share of env steps spent in the phase for such an agent.
  - A trained agent survives longer, so its share would be lower. The mean phase steps per start
    are reported too, so the share for any agent episode length L is phase / (phase + L).
- K = 0 is the plain-reset reference. The emulator is deterministic, so every plain reset starts at
  the same x.
- The 7 configs run in parallel processes (forkserver, as in `src/vec_env.py`). The results go to
  `results/smoke/explore_go.json`, the table to `explore_go.md` and the plot to
  `explore_go_start_x.png`.
- The hand-written answers in the md file are kept when the script regenerates the tables, as in
  `cost_model.py`.

## Results (`results/smoke/explore_go.md`, `explore_go_start_x.png`)

- With k = 0, every start is at x = 40.
- With K = 136, right-biased: start x from ~40 to ~720 (median 340). All starts stay in 1-1.
- Starts pile up at ~580–600, where random play stalls (step 01: median max_x 597). Neither the
  right bias nor K = 300 gets them past ~760.
- **Cost** for an untrained agent: 36–39% of env steps at K = 136, 64–66% at K = 300.
  - About a third of the phases at K = 136 are discarded, mostly because Mario dies (156/186)
    rather than stalls (34/75).
  - For a trained agent with longer episodes the share falls: phase / (phase + L) = 83 / (83 + L)
    at K = 136.
- Reading: the precondition holds, but only partly. The phase gives start states a plain reset
  never gives, but only over the first ~700 px. A trained pure-exploration agent (the paper's PPO
  and APPO variants) would be needed to reach further.

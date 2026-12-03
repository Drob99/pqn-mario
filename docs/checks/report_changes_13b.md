# Report changes in steps 13a–13b, for members to review on Friday

Every sentence that someone other than its owner changed, by section and owner, old -> new. Changes made to
citation keys only (13a: the lecture numbers) are listed at the end. Numbers did not change: `audit_numbers.py`
reports 0 FAIL, and every number a section had is still in it.

## Sec. 1 Paper summary — Omar

| Old | New |
|---|---|
| Since the data come from the current policy with ε-greedy exploration, they are close to on-policy. | PQN keeps all three parts of the deadly triad (Sutton and Barto, Sec. 11.3; Lecture 11): function approximation (a convolutional network), bootstrapping (λ-returns built on max_a Q) and off-policy data. / Its data are off-policy because the targets are greedy while actions are ε-greedy, and each batch is reused for several epochs while the network changes. / Parallel environments make the data fresh, not on-policy; PQN relies on LayerNorm for stability. |
| (new, after "…takes several epochs of minibatch steps on them.") | Like Peng's Q(λ) (Peng and Williams, 1996), these returns use no importance-sampling correction and do not cut traces for the off-policy data. / Kozuno et al. (2021) prove that Peng's Q(λ) still converges to an optimal policy, under the condition that the behavior policy slowly tracks a greedy policy. |
| Our narrow starter network has no ℓ2 term, … | Our starter network has no ℓ2 term, … |

## Sec. 3 Implementation — Omar

| Old | New |
|---|---|
| (new, after "…or 512 transitions.") | Since PQN collects 512 steps per rollout, its runs end at 5,000,192 environment steps, 192 more than DDQN's 5,000,000 (0.004%). |

## Sec. 4 Results vs. baseline — Muhammet

The two theory fixes added words, so other sentences were shortened to stay within the 393-word cap.

| Old | New |
|---|---|
| The repeated evaluation matched all 60 shared episodes exactly. | The held-out evaluation ran once to completion. / An earlier run, stopped by a CPU configuration problem and never used, matched it exactly on all 60 episodes both completed, so the evaluation is deterministic. |
| We submitted …, selected before seeing held-out results. | We submitted …, chosen by a rule fixed before any 2-1 episode. |
| DDQN improved faster initially, but PQN ultimately learned more than either DDQN variant (Fig. 1a). | DDQN improved faster at first, but PQN learned more than either DDQN variant (Fig. 1a). *(word cut)* |
| Even PQN's lowest-scoring seed exceeded DDQN's highest-scoring seed. | PQN's worst seed beat DDQN's best. *(word cut)* |
| PQN's advantage extended to the unseen stage 2-1, although no agent cleared it. | PQN's advantage extended to the unseen stage 2-1. *(word cut; "None of the evaluated checkpoints cleared 2-1" follows)* |
| Nine episodes began after a fixed delay of 1 to 30 no-op actions, producing different starting states. | … no-op actions, giving different starts. *(word cut)* |
| Each ended on a stage clear or life loss; we measured its furthest horizontal position, max x. | …; we recorded its furthest x-position, max x. *(word cut)* |
| This suggests better transfer, though evidence from one held-out stage remains limited. | This suggests better transfer, though one held-out stage is limited evidence. *(word cut)* |
| PQN trained about eight times faster in wall-clock time, although the hardware allocations differed. | PQN trained about eight times faster in wall-clock time, on different hardware allocations. *(word cut)* |

## Sec. 6 Claims vs. reality — Ans

| Old | New |
|---|---|
| … mattered more than its stability guarantee. | … mattered more than its role in the stability analysis. |
| Table 4 row 5: Thm. 2 assumes ℓ2 regularization and a wide network; our runs have neither. | Thm. 2 assumes ℓ2 regularization and a width above an unspecified k′; we use no ℓ2 term and cannot check the width. |

## Sec. 7.1 λ sweep — Abdou

Abdou's revision (PR #25) was merged as he wrote it, including his own `% src` fix. Then:

| Old | New |
|---|---|
| We varied λ because PQN's 0.65 came from Atari, while Mario sometimes gives large, rare stage bonuses. | We changed λ because we observed that PQN's 0.65 was tuned only on Atari (Gallici et al., 2025, Sec. 5.5), while Mario sometimes gives large, rare stage bonuses. *(handout form; #28)* |
| At λ = 1, it is the return cut off at the end of the 32-step rollout. | At λ = 1, it is the multi-step return to the end of the 32-step rollout, bootstrapped there with max_a Q. |

## Citation keys only (step 13a, no prose)

- Sec. 1: DQN -> Lecture 14; Double DQN -> Lectures 14, 15.
- Sec. 7.3 (Ans): PPO -> Lecture 19 (was Lectures 16–20).

## Unchanged by request or already fine

- Sec. 5 (Abdou): "We expected slower learning or divergent Q-values." This was already Abdou's wording, so the
  theory nit does not apply.
- Sec. 2 (Selim), Sec. 7.2 (Selim), Sec. 9 (Selim), Sec. 8: unchanged.

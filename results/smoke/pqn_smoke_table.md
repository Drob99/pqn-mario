| run | env steps reached | episodes (last 100k) | mean max_x (last 100k) | share clearing 1-1 (last 100k) | first 1-1 clear at env step | max |Q| raw (last 100k) | TD loss raw (mean, last 100k) | greedy checkpoint | greedy stages_cleared | greedy last_stage | greedy max_x | greedy steps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ln_off_rs1/0 | 1000000 | 847 | 698.8 | 0.0 | None | 522.2 | 443.79 | final.pt | 0 | 1-1 | 722 | 6016 |
| ln_off_rs15/0 | 1000128 | 383 | 1435.9 | 0.005 | 983856 | 715.6 | 473.17 | final.pt | 0 | 1-1 | 1524 | 167 |
| ln_off_rs15/1 | 1000128 | 450 | 1075.5 | 0.0 | None | 579.6 | 427.57 | final.pt | 0 | 1-1 | 1649 | 342 |
| ln_on_rs1/0 | 1000224 | 412 | 1045.0 | 0.0 | None | 440.8 | 318.26 | final.pt | 0 | 1-1 | 1216 | 579 |
| ln_on_rs15/0 | 1000272 | 394 | 1668.2 | 0.0 | None | 715.0 | 471.66 | final.pt | 0 | 1-1 | 1790 | 205 |
| ln_on_rs15/1 | 999520 | 653 | 810.3 | 0.0 | None | 589.2 | 141.79 | final.pt | 0 | 1-1 | 1125 | 4129 |
| ddqn_ref/0 | 398561 | 198 | 1618.8 | 0.793 | 151894 | — | — | step_0250000.pt | 1 | 1-2 | 1345 | 535 |

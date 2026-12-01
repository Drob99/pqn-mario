# cand5m ablation (scripts/analyse_cand5m.py)

Seeds 0 / 1 / 2. |Q| bound with stage bonuses: 3200 raw.

| run | S (last 500k) | clear share (last 500k, mean of 5 windows) | guard events | stopped non-finite at | max abs Q raw (whole run) | TD loss raw (last 500k) | median pre-clip grad norm |
|---|---|---|---|---|---|---|---|
| method: PQN LN-on | 1.24 / 1.283 / 1.271 | 0.945 / 0.925 / 0.9354 | 0 / 0 / 0 | None / None / None | 1361 / 1437 / 1416 | 525.3 / 643.5 / 602.5 | 9.58 / 10.27 / 10.05 |
| ablation: PQN LN-off | 0.8922 / 0.8616 / 0.8323 | 0.8041 / 0.8563 / 0.7585 | 0 / 0 / 0 | None / None / None | 1465 / 1420 / 1465 | 743.2 / 634.2 / 836.3 | 30.73 / 31.18 / 30.23 |

```
{
 "ablation": {
  "(a) all 3 pairs": true,
  "mean difference": 0.40254838807324855,
  "larger spread": 0.05985233599612694,
  "(b) difference > spread": true,
  "verdict": "LN-on > LN-off"
 }
}
```

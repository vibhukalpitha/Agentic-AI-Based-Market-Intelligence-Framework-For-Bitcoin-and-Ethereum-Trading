# S4 round 3 with the monthly refresh (protocols M3, M4 and M5): the final choice on DEV
DEV and CAL only, TEST closed. Settings eb6a54b47478, code 3a7b794, 2026-12-27 (Kaggle, T4). Two false episodes per symbol-day.

| Candidate | Shown | Unseen | Real 2019 pumps | Mean | Mean without refresh | Unseen without refresh |
|---|---|---|---|---|---|---|
| SEQ4 | 0.919 | 0.481 | 1.000 | 0.800 | 0.745 | 0.372 |
| SEQ4A | 0.938 | 0.550 | 1.000 | 0.829 | 0.733 | 0.361 |
| SEQ4G | 0.931 | 0.538 | 1.000 | 0.823 | 0.731 | 0.379 |
| **SEQ4AG (chosen)** | 0.931 | **0.595** | 1.000 | 0.842 | 0.716 | 0.367 |
| SEQ4_S | 0.906 | 0.556 | 0.827 | 0.763 | 0.760 | 0.423 |
| SEQ4A_S | 0.925 | 0.575 | 0.769 | 0.756 | 0.741 | 0.405 |

**The refresh is adopted:** the mean rises by 0.126 (needed 0.02), no real pump is lost.
SEQ4AG = mean rank of autoencoder, XGBoost, transformer (known and unknown output), co-movement and T-GNN, in one channel.
Against the best choice without refresh (SEQ4_S) the mean rises from 0.760 to 0.842 and the unseen recall from 0.423 to 0.595.

| Family never shown | Refreshed | Same score without refresh | Best simple rule |
|---|---|---|---|
| F1 pump and dump | 0.85 | 0.27 | **0.92** |
| F2 wash | 1.00 | 1.00 | 0.04 |
| F3 rush burst | 0.18 | 0.15 | 0.00 |
| F4 sweep | 0.93 | 0.59 | 0.81 |
| F5 contextual | 0.50 | 0.12 | 0.08 |
| F6 drift | 0.11 | 0.07 | 0.04 |

| ID | Measured | Verdict |
|---|---|---|
| H-S4 | above the best simple rule in 5 of 6 unseen families | passed |
| H-G1 | T-GNN added to SEQ4A, unseen: 0.594 against 0.550, [+0.019, +0.075] | passed |
| H-G2 | T-GNN alone, with against without edges: 0.375 against 0.412, [-0.113, +0.031] | **failed** |
| H-N1 | scan added to SEQ4A, unseen: 0.575 against 0.550, [-0.025, +0.069] | **failed** |

| Detector, refreshed | Recall A (95% CI) | Recall B | Real 2019 pumps |
|---|---|---|---|
| **fused** | 0.931 [0.894, 0.969] | 0.850 | 1.000 |
| transformer, known | 0.931 | 0.769 | 1.000 |
| XGBoost | 0.806 | 0.706 | 1.000 |
| transformer, unknown | 0.787 | 0.775 | 0.615 |
| scan (not in the score) | 0.512 | 0.569 | 0.000 |
| T-GNN without edges (not in the score) | 0.412 | 0.594 | 0.000 |
| T-GNN | 0.375 | 0.556 | 0.000 |
| autoencoder | 0.369 | 0.406 | 0.962 |
| co-movement | 0.344 | 0.475 | 0.135 |

Fused by family when all were shown: F1 1.00, F2 1.00, F3 0.81, F4 1.00, F5 0.92, F6 0.85.

- The largest gains of the refresh are F1, F4 and F5. F3 and F6 stay weak when they were never shown.
- The T-GNN helps the score, but its edges do not: without edges it is not worse when it works alone. So it is not shown that the relations between the features matter. This is said openly wherever the T-GNN is named.
- For events of shown kinds the transformer alone is as good as the fused score on version A. The fused score is better on version B (0.850 against 0.769) and on kinds never shown.
- These DEV days were used to choose, so the numbers are optimistic. TEST decides (protocol T1).

Levels on CAL (untouched real days): ALERT p <= 0.0034, WATCH p <= 0.011333, fixed; 1.99 ALERT episodes per symbol-day.
DEV events that reach ALERT: 0.819 (A), 0.731 (B); WATCH or ALERT: 0.963, 0.887.

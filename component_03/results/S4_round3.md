# S4 round 3: Integrity Score with the scan and the graph network, without the monthly refresh (protocols M3 and M5)
DEV only, TEST closed. Settings eb6a54b47478, code 3a7b794, 2026-12-27 (Kaggle, T4). Two false episodes per symbol-day. The refreshed comparison (M4) still runs and decides.

| Candidate | Shown | Unseen | Real 2019 pumps | Mean |
|---|---|---|---|---|
| MEAN3 | 0.700 | 0.161 | 1.000 | 0.620 |
| SEQ4 (round 1) | 0.863 | 0.372 | 1.000 | 0.745 |
| SEQ5 | 0.838 | 0.303 | 1.000 | 0.714 |
| TWO | 0.812 | 0.330 | 0.981 | 0.708 |
| SEQ4A | 0.838 | 0.361 | 1.000 | 0.733 |
| SEQ4G | 0.812 | 0.379 | 1.000 | 0.731 |
| SEQ4AG | 0.781 | 0.367 | 1.000 | 0.716 |
| **SEQ4_S (chosen)** | 0.856 | **0.423** | 1.000 | 0.760 |
| SEQ4A_S | 0.838 | 0.405 | 0.981 | 0.741 |

| Family never shown | SEQ4 | SEQ4_S | SEQ4_S, family shown | Best simple rule |
|---|---|---|---|---|
| F1 pump and dump | 0.23 | 0.39 | 0.96 | **0.92** |
| F2 wash | 0.96 | 0.96 | 1.00 | 0.04 |
| F3 rush burst | 0.04 | 0.18 | 0.67 | 0.00 |
| F4 sweep | 0.85 | 0.85 | 1.00 | 0.81 |
| F5 contextual | 0.08 | 0.08 | 0.85 | 0.08 |
| F6 drift | 0.07 | 0.07 | 0.67 | 0.04 |

| ID | Measured | Verdict |
|---|---|---|
| H-S4 | above the best simple rule in 4 of 6 unseen families (F4 by 0.04, F6 by one event) | passed, narrowly |
| H-S5 | all 52 real pumps of late 2019; price only 0.981 | passed |
| H-N1 | scan added to SEQ4A, unseen families: 0.406 against 0.362, [+0.019, +0.069] | passed |
| H-G1 | graph network added to SEQ4A, unseen families: 0.369 against 0.362, [-0.037, +0.050] | **failed** |
| H-G2 | graph network alone, with against without edges: 0.256 against 0.256, [-0.044, +0.044] | **failed** |

- The scan helps with F1 and F3. It does nothing for F5 and F6: alone it finds 0.00 and 0.04 there, far below the screening of M5 (0.35 to 0.71 for single statistics on days with their own normal minutes).
- For a pump the models never saw, a simple rule is still much better (0.92 against 0.39).
- The gain of the graph network in the small check of M3 did not come back, and its edges made no difference.

Levels on CAL (untouched real days): ALERT p <= 0.0024, WATCH p <= 0.008, adaptive; 1.93 ALERT episodes per symbol-day. DEV events that reach ALERT: 0.694 (A), 0.644 (B); WATCH or ALERT: 0.906, 0.812.

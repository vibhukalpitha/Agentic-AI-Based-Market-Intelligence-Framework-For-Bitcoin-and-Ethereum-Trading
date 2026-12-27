# S4 round 1: Integrity Score with the new transformer (protocol M2)
DEV only, TEST closed. Settings 39dd01110150, code 0752c03, 2026-12-26. Two false episodes per symbol-day.

| Detector | Recall A (95% CI) | Recall B | Real 2019 pumps | F1 | F2 | F3 | F4 | F5 | F6 |
|---|---|---|---|---|---|---|---|---|---|
| **fused (SEQ4)** | 0.863 [0.819, 0.906] | 0.775 | 1.000 | .96 | 1.00 | .67 | 1.00 | .85 | .70 |
| sequence_known | 0.900 [0.844, 0.944] | 0.750 | 1.000 | .96 | 1.00 | .74 | 1.00 | .85 | .85 |
| xgboost | 0.725 [0.644, 0.812] | 0.669 | 1.000 | 1.00 | 1.00 | .41 | .89 | .58 | .48 |
| transformer (M1) | 0.619 [0.531, 0.694] | 0.506 | 1.000 | .73 | .93 | .59 | .89 | .31 | .26 |
| autoencoder | 0.375 [0.319, 0.431] | 0.369 | 0.962 | .92 | .85 | .22 | .22 | .00 | .04 |
| max_z | 0.294 [0.244, 0.338] | 0.194 | 1.000 | .92 | .00 | .00 | .81 | .00 | .04 |
| isolation_forest | 0.287 [0.244, 0.331] | 0.225 | 1.000 | .89 | .04 | .00 | .81 | .00 | .00 |
| sequence_unknown | 0.250 [0.175, 0.338] | 0.375 | 0.000 | .12 | .89 | .04 | .30 | .08 | .07 |
| price_only | 0.194 [0.131, 0.263] | 0.194 | 0.981 | .69 | .00 | .00 | .48 | .00 | .00 |
| xgboost_disturbed | 0.181 [0.106, 0.256] | 0.369 | 0.000 | .39 | .56 | .04 | .07 | .04 | .00 |
| one_liner | 0.087 [0.044, 0.138] | 0.069 | 0.962 | .19 | .04 | .00 | .22 | .08 | .00 |

Families never shown (each scored by models trained without it): F1 .23, F2 .96, F3 .04, F4 .85, F5 .08, F6 .07, mean 0.372. Best simple rule: .92, .04, .00, .81, .08, .04.

| ID | Measured | Verdict |
|---|---|---|
| H-S4 | above the best simple rule in 4 of 6 unseen families (F4 by 0.04, F3 and F6 by one event each) | passed, narrowly |
| H-S5 | all 52 real pumps of late 2019, price only 0.981 | passed |

Levels on CAL (untouched real days): ALERT p <= 0.0024, WATCH p <= 0.008, adaptive; 1.93 ALERT episodes per symbol-day. DEV events that reach ALERT: 0.694 (A), 0.637 (B); WATCH or ALERT: 0.919, 0.812.

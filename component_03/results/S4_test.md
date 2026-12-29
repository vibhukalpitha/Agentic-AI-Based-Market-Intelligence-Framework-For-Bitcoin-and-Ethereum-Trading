# TEST of the Integrity Score (protocol T1), opened once
Opened 2026-12-28 08:37 UTC, Kaggle T4, code 302c478, settings eb6a54b47478. Score SEQ4AG with monthly refresh, as frozen on DEV and CAL.
1 October 2025 to 30 November 2026: 852 untouched symbol-days. Planted events: A 320, B 320 (planted in another way), F8 160 + 160 (fake breakout, never shown to any model).
Recall at 2 false episodes per symbol-day. This table is final; nothing is changed after it.

| Detector | Recall A (95% CI) | Recall B | F8 A (95% CI) | F8 B | Median delay, min |
|---|---|---|---|---|---|
| **Integrity Score (fused)** | **0.887** [0.859, 0.912] | **0.912** | **0.906** [0.850, 0.956] | **0.956** | 0.0 |
| fused, no monthly refresh | 0.825 [0.787, 0.863] | 0.816 | 0.819 [0.750, 0.881] | 0.812 | 0.0 |
| transformer, known patterns | 0.931 [0.897, 0.959] | 0.831 | 0.912 [0.850, 0.963] | 0.831 | 0.0 |
| transformer, unknown patterns | 0.794 [0.762, 0.828] | 0.784 | 0.769 [0.713, 0.825] | 0.931 | 0.0 |
| XGBoost | 0.800 [0.759, 0.841] | 0.775 | 0.863 [0.806, 0.912] | 0.887 | 0.0 |
| co-movement | 0.444 [0.388, 0.503] | 0.591 | 0.550 [0.431, 0.675] | 0.787 | 1.0 |
| T-GNN (feature graph) | 0.391 [0.334, 0.444] | 0.647 | 0.531 [0.450, 0.613] | 0.869 | 2.0 |
| autoencoder | 0.347 [0.294, 0.400] | 0.378 | 0.163 [0.081, 0.250] | 0.287 | 1.0 |
| rule: max_z | 0.312 [0.272, 0.353] | 0.234 | 0.056 [0.019, 0.106] | 0.056 | 0.0 |
| rule: isolation forest | 0.303 [0.259, 0.344] | 0.244 | 0.087 [0.037, 0.144] | 0.081 | 0.0 |
| rule: price only | 0.206 [0.166, 0.247] | 0.225 | 0.087 [0.025, 0.175] | 0.056 | 0.0 |
| rule: one-liner | 0.131 [0.091, 0.181] | 0.106 | 0.119 [0.037, 0.225] | 0.119 | 0.0 |

| Family (A) | F1 pump and dump | F2 wash | F3 rush burst | F4 sweep | F5 contextual | F6 drift |
|---|---|---|---|---|---|---|
| Fused | 1.00 | 0.98 | 0.91 | 0.93 | 0.85 | 0.67 |
| Fused, family left out of training | 0.92 | 0.96 | 0.58 | 0.83 | 0.35 | 0.37 |
| Best simple rule | 0.90 | 0.13 | 0.00 | **0.85** | 0.17 | 0.09 |
| F8 found by the same left-out models | 0.91 | 0.91 | 0.90 | 0.92 | 0.82 | 0.91 |

| ID | Measured | Verdict |
|---|---|---|
| H-S1 | +0.575 [+0.528, +0.625] against max_z, the best simple rule | passed |
| H-S2 | +0.087 [+0.047, +0.125] against XGBoost | passed |
| H-S3 | recall A - B = -0.025 | passed |
| H-S6 | ALERT minutes are 1.22 times the level, 1.92 episodes per symbol-day | passed |
| H-S7 | 19 of 28 symbol-months inside 0.7 to 1.3 (68%, needed 80%) | **FAILED** |
| H-S8 | above the best simple rule in 5 of 6 unseen families | passed |
| H-S9 | F8: +0.787 [+0.675, +0.881] against the best simple rule on F8 | passed |
| H-S10 | monthly refresh: +0.062 [+0.028, +0.097] | passed |

| Events that reach | A | B | F8 A | F8 B |
|---|---|---|---|---|
| ALERT | 0.756 | 0.728 | 0.675 | 0.725 |
| WATCH or ALERT | 0.894 | 0.894 | 0.912 | 0.956 |

## What it means
- The score finds a pattern that no model was ever shown (F8) as well as the shown ones. F8 shares parts with F1 and F4 (protocol T1, section 2); models trained without F1 still find 0.91 and without F4 0.92.
- Families left out of training: F1, F2 and F4 stay above 0.8, F3 falls to 0.58, F5 and F6 to about a third. For F4 a simple rule is slightly better (0.85 against 0.83).
- On version A the known-pattern output of the transformer alone is higher than the fused score (0.931 against 0.887). On version B, planted in another way, it falls to 0.831 while the fused score reaches 0.912. No candidate is exchanged after TEST.
- **H-S7 failed:** in 9 of 28 symbol-months the number of alerts left the allowed range. Over all months together it is inside (1.22, H-S6). All nine have too many alerts, none too few:
  BTC 2025-12 1.38, 2026-02 1.37, 2026-03 1.79, 2026-07 1.71, 2026-09 1.72, 2026-11 1.61; ETH 2025-11 1.34, 2026-06 1.40, 2026-07 1.44.
  The level was fixed on CAL and is not changed now. The live service has to watch the monthly number of alerts.
- All events are planted into real days. The numbers say how well planted patterns are found, not how much real manipulation there is. Real pumps from 2020 onward follow in S6.

## Three known market events (illustration, no labels, no verdict)
ALERT minutes of the day, and of the same weekday one week before. These are events, not proven manipulation.

| Day | Event | BTC | ETH |
|---|---|---|---|
| 2024-08-05 (DEV) | worldwide sell-off | 0 (before: 2) | 21 (before: 7) |
| 2025-02-21 (DEV) | theft at the Bybit exchange | 1 (before: 3) | 5 (before: 0) |
| 2025-10-10 (TEST) | record wave of liquidations | 39 (before: 4) | 59 (before: 6) |

- The picture is mixed. On 2025-10-10 both coins are in ALERT during the crash. On 2024-08-05 only ETH is; BTC falls by about 15% and reaches only WATCH. On 2025-02-21 the alerts are in the morning, none during the fall in the afternoon.
- Why BTC gets no ALERT on 2024-08-05: a near miss. Its smallest p-value is 0.0037, the ALERT level is 0.0034. The fused score reaches 1.35, and 38 minutes of the week before were as high or higher; on ETH it reaches 2.56 and no minute of the week before does.
  Single detectors do react on BTC (largest rank of the day: known patterns 3.2, T-GNN 3.1, unknown patterns 3.0, autoencoder 2.2, XGBoost 2.2, co-movement 1.7), but these maxima need not be in the same minute, and the score is a mean over detectors, so it stays low when they do not agree at the same time.
  Two things of the design meet here: the score wants agreement, and "rare" is judged against the last 7 days, so a loud week hides a loud day. What made those 38 minutes loud was not looked at. Nothing is changed for one day that is known by name.

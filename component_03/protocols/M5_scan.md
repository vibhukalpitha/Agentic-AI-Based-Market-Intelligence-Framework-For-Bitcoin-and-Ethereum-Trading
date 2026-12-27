# Protocol M5: a scan at several time scales that needs no training on manipulation
Written: 2026-12-27, before its code and before any DEV result of it. Known at this time: DEV results of scoring round 1 (protocol M2). TEST is closed.

## Why
On DEV the chosen score SEQ4 finds only 0.37 of the events of kinds it was never shown: F3, F5 and F6 are below 0.10 and F1 is far below a simple rule (0.23 against 0.92).
Ideas from the literature:
- simple statistics often equal large networks in anomaly detection ([Sarfraz et al., ICML 2024](https://arxiv.org/abs/2405.02678v3));
- anomalies that last for different times need means over different lengths ([Fisch et al., CAPA](https://arxiv.org/abs/1806.01947));
- comparing the newest window with the time before it finds a change of level ([TWIN](https://arxiv.org/abs/2510.11348));
- supervised and unsupervised detectors together find more unknown attacks than either alone ([arXiv 2202.13611](https://arxiv.org/abs/2202.13611)).

## Screening
Days of the small checks of M2 and M4 (2023: 13 days of TRAIN; Aug 2024 and Feb 2025: ten days each inside DEV), planted events of the same code, 2 false episodes per symbol-day.
Recall of the four statistics alone. None of them is shown any manipulation.

| Statistic | finds mostly | 2023 | Aug 2024 | Feb 2025 |
|---|---|---|---|---|
| relations: distance of one minute after the usual relations are removed | F3 rush burst | .73 | .51 | .74 |
| size: mean square of one minute | F1 pump and dump | .53 | .69 | .81 |
| the same | F4 sweep | .62 | .63 | .82 |
| drift: three largest means over 20 minutes (own normal days as reference) | F6 drift | .63 | .54 | .51 |
| change: distance between the last 10 minutes and the hour before | F5 contextual | .71 | .41 | .35 |

In the score, as a second channel (either channel can raise an alert, both share one budget). Mean over the unseen families, without F2 in 2024 and 2025:

| | 2023 | Aug 2024 | Feb 2025 |
|---|---|---|---|
| SEQ4A, models as they were | 0.779 | 0.280 | 0.280 |
| SEQ4A and scan, models as they were | 0.727 | 0.384 | 0.465 |
| SEQ4A, refreshed (M4) | | 0.427 | 0.509 |
| SEQ4A and scan, refreshed | | 0.536 | 0.562 |

Shown families: 0.952 to 0.929 (2023), 0.665 to 0.684 (Aug), 0.674 to 0.697 (Feb). Close to its own training days the scan costs a little, later it helps.
**Limits:** the four statistics, their lengths and the second channel were picked after looking at all three periods, about 100 variants were compared, and the periods are small. These numbers are therefore too good.
A planted F5 event begins at once, which the change statistic likes; a manipulator who starts slowly would be harder to see. F6 stays weak in the full score.

## Plan
1. **The scan** (`models/scan.py`, `configs/scan.yaml`): each of the four statistics is ranked among normal minutes, the largest rank counts. No family and no disturbance is used, so one scan serves every left-out family.
2. It is fitted on normal TRAIN minutes, and with the refresh of M4 every month on half TRAIN and half the last 30 days.
3. **Scoring round 3:** the candidates of round 2 plus SEQ4_S and SEQ4A_S (SEQ4 or SEQ4A in one channel, the scan in the second). The rule stays: mean of shown, unseen and real pumps on DEV, ties within 0.01 go to the simplest.
   The refresh of M4 is decided with the same rule as before, now with these candidates too. This is the last round on DEV.
4. **H-N1:** on DEV, unseen recall of SEQ4A_S is above SEQ4A (all events, paired, 95% interval over days above 0). Reported whatever is chosen, with and without the refresh.
5. If the rule does not choose the scan, it is reported as tested and not used in the score.

## Result
**Without the refresh (2026-12-27, DEV):** SEQ4_S is chosen (mean 0.760, SEQ4 0.745). Unseen recall rises from 0.372 to 0.423. **H-N1 passed:** 0.406 against 0.362, [+0.019, +0.069]. F1 and F3 gain, F5 and F6 do not. Table: `results/S4_round3.md`.
**With the refresh (2026-12-27, DEV): H-N1 failed** (0.575 against 0.550, [-0.025, +0.069]), and the candidates with the scan lose real pumps (0.827 and 0.769 against 1.000). The scan is reported as tested and **not used** in the score. Table: `results/S4_round3_refreshed.md`.

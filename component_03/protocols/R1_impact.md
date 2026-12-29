# Protocol R1: how strongly does the market move around an alert, and how long until it is back to usual? (contribution 2)
Written: 2026-12-27, before the code ran on any real alert. TEST is closed.

## Method (`src/c03/impact/`, `configs/impact.yaml`)
1. **Event:** one ALERT episode of the frozen score. Episodes at most 5 minutes apart are one, as in S4.
2. **Indicators per minute:** volatility (root of the summed squared one-second moves), volume, size of the price move. Spread and depth within 10 basis points only on the order-book days of protocol L2.
3. **Usual for this hour:** every half hour of the day has a factor, the middle value of its last 14 days (daily patterns: Andersen and Bollerslev 1997). Only earlier days are used.
4. **Baseline:** mean of the minutes before the event without its last 5 (estimation window before the event: MacKinlay 1997), divided by the factor of the hour. Length 10, 15 or 30 minutes: the length whose pseudo-events on DEV are closest to 1 is taken.
5. **Ratio** = mean of the last 5 minutes / (baseline x factor). 1 = usual. For depth the ratio is turned around, so more than 1 always means disturbed.
   **Level** = mean of the ratio from the start to the end of the event; **peak** = its largest value up to 10 minutes after the end.
6. **Recovery:** first minute after the last ALERT minute from which the market is calm: the mean of the next 5 minutes is at most 1.2 times the usual, and this also holds for the 2 minutes that follow.
   It is known only 7 minutes later; with means of the past minutes instead, a planted recovery came out about 4 minutes late. The market has recovered when volatility, volume and price move all have.
   Not seen within 120 minutes, a new alert or missing data: **censored**, never "recovered". Kaplan-Meier curves use these cases correctly.
7. **Controls:** for every alert up to 5 quiet moments of the same coin with the same length, same half hour of the day, weekday or weekend, same third of baseline volatility, no ALERT within 2 hours.
8. **Impact level** of an alert: place of its mean log peak among the **earlier** alerts of the coin; low below 50%, medium up to 90%, high above. No level before 30 earlier alerts.

Differences to the plan of the master report, both design choices: the report asks for the indicator inside plus and minus 20% for 3 minutes. One minute of volume jumps by far more than 20% on quiet days, so means of 5 minutes are used, and only the disturbed side counts.

Tried before this text was final, without any alert: random moments of 60 real coin-days of 2022 and 2023 (TRAIN), only to see that the numbers behave. Their middle level was 0.90 to 0.98, a little below 1 because one busy minute lifts a mean more than quiet minutes lower it; about 95% were "recovered", after 1 to 3 minutes. So a few minutes of recovery time are noise, and alerts must be read beside their controls.

## Checks and hypotheses
Sensitivity: tolerance 10% and 30%, 1 and 5 minutes. DEV fixes the baseline length; CAL is looked at for errors only; the hypotheses are decided on TEST, after the score was opened there.

| ID | Statement | Pass |
|---|---|---|
| V5 | pseudo-events at random quiet moments show no impact | median level of every indicator between 0.9 and 1.1, with its 95% interval over days |
| V5b | a known recovery time that was planted into made-up minutes comes back | median error at most 3 minutes |
| H-R1 | alerts have a larger impact than their controls | mean difference of the log peak above 0 for each of the three indicators, 95% interval over days |
| H-R2 | more evidence, larger impact | rank correlation of evidence level (S5) and impact above 0, 95% interval over days |
| H-R3 | leaving out censored cases makes recovery look too fast | Kaplan-Meier median minus the median of the uncensored cases above 0, 95% interval over days |
| H-R4 | price-based indicators recover before spread and depth | only described, few days |

## Additions of 2026-12-28, before the code ran on any real alert
The code for H-R2 and H-R4 was still missing. How they are measured (`src/c03/impact/links.py`):
- **H-R2:** evidence level as in protocol E1 part B, from the stored scores: the highest level among the ALERT minutes of the alert, as the live service shows it. Impact = mean log peak. Spearman's rank correlation, 95% interval over days.
  A long alert has more chances for a high level and for a high peak. Therefore the same correlation is shown with the mean ratio during the alert, and the median length per level. These two do not decide.
  "Rare" and "models agree" come from the same score that raises the alert, so a positive result means that the level is useful for ordering alerts, not that it is independent proof.
- **H-R4:** good order-book days of protocol L2 that lie inside TEST, only from its TRAIN and TUNE parts; the days of the order-book TEST stay closed. Spread = middle value of a minute, in basis points; depth = what waits within 10 basis points on both sides.
  The days are single days, so spread and depth have no factor for the hour. Beside the alerts: random quiet moments of the same days, five per alert. Nothing is judged outside these days; an alert whose recovery runs past the end of the day is censored. No verdict.
- Also shown: recovery curves of alerts and controls, recovery by impact level and by evidence level.

**Limits:** the score reacts to volume and price itself, so part of H-R1 is there by construction; the size and the time back to usual are the results, not the fact that alerts are loud. An association is no cause. Volume may contain wash trades.

## Result (2026-12-28, code 53ece79, settings 244ecb48bc5f)
Full tables: `results/S7_impact.md`. Baseline 10 minutes, fixed on DEV. TEST: 1,639 alerts, measured once.

| ID | TEST | Verdict | DEV |
|---|---|---|---|
| V5 | median level at quiet moments: volatility 0.964, volume 0.947, price move 0.982 | passed | passed |
| H-R1 | peak 1.33, 1.55 and 1.30 times that of the controls (log difference 0.283, 0.438, 0.265, all intervals above 0) | passed | passed |
| H-R2 | rank correlation 0.081 [0.025, 0.132] | passed by the rule, **not used as a finding** | **FAILED**, 0.061 [0.000, 0.120] |
| H-R3 | 5 minutes [4, 6] | passed | passed, 4 [3, 5] |
| H-R4 | peak of spread 1.0 and of depth 1.05, at quiet moments 1.0 and 1.03 | described only: no visible disturbance, so no order of recovery can be read | - |

H-R2 is written down as passed because the rule said so, but it carries nothing: the correlation is close to 0, the second reading (mean during the alert) includes 0 at 0.042 [-0.010, 0.092], and MODERATE lies below LIMITED.

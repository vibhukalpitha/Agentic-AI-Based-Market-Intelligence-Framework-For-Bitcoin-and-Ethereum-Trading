# Protocol T1: opening TEST, once, with the refreshed score
Written: 2026-12-27, after the DEV and CAL result of protocol M4 (refresh adopted, SEQ4AG) and before any model of a TEST month was trained or any TEST minute was scored.
It completes `S4_score.md`, sections 6 and 8, for a score whose models change every month, and adds one family that nobody was shown. Settings: `configs/fake_breakout.yaml`; everything else stays frozen.

## 1. Models of the TEST months (1 October 2025 to 30 November 2026)
- The same procedure as in M4, continued: on the first day of each month the models learn from the 30 days before it and from TRAIN. **No minute of a month is ever scored by a model that has seen it or a later one.**
  The recent days carry no labels and no planted events. The events planted into TEST days are never used in training.
- Only the detectors inside the chosen score are trained. For H-S8 the transformer and XGBoost are also trained without each family. The transformers without one family go on through the CAL months, which M4 did not need.
- Fusion, ALERT and WATCH level: as frozen in `refresh.json`. Ranks: per month, as in M4.
- The score without refresh (`frozen.json`, SEQ4_S) is scored beside it with its own frozen settings.

## 2. F8, fake breakout: only a test, never in training
Decided by the author on 2026-12-26: known patterns are spoofing and liquidity manipulation (order books, protocol L2); the fake breakout is used to test an unseen kind.

**What it is.** Somebody pushes the price just beyond the high or low of the last hour, so that others follow and stop orders are reached, and then trades the other way while the price falls back.
- The closest legal description is "momentum ignition": orders "likely to start or exacerbate a trend and to encourage other participants to accelerate or extend the trend in order to create an opportunity to close out or open a position at a favourable price"
  ([Commission Delegated Regulation (EU) 2016/522](https://www.legislation.gov.uk/eur/2016/522/data.htm?view=plain), Annex II).
- Prices move unusually fast when they reach levels where stop-loss orders collect ([Osler, Federal Reserve Bank of New York, Staff Report 150](https://www.newyorkfed.org/research/staff_reports/sr150.html)).

**How it is planted** (`synth/injectors.py`, same code path as F1 to F6, versions A and B). All numbers are DESIGN CHOICES; no published measurement of their size was found.

| Part | Minutes | Added trades | Price |
|---|---|---|---|
| push | 3, 5 or 10 | rising to the peak, 90% on the side of the push | from the real price to the high (low) of the last 60 minutes and a bit beyond |
| hold | 1, 2 or 3 | half the peak, both sides | stays beyond the level |
| back | 3, 5 or 10 | falling from the peak, 90% on the other side | returns to the real price |

- Beyond the level: 2, 4 or 6 times the usual one-minute move (weak, medium, strong). Volume at the peak: robust z of 1, 2 or 3, as for wash trading.
- Place: the minute of its time slot at which the price is nearest to the high or low of the last hour. A manipulator would choose such a moment; it also keeps the push small.
- 20 symbol-days of TEST that carry no other planted event, 8 events each: 160 events per version.
- **Limit:** F8 shares parts with families the models were shown (one-sided volume of F4, rise and fall of F1). It is a new combination, not something without any relation. This is said beside the result.
  Therefore the recall of F8 is also given for the models trained without F1 and without F4.

## 3. Hypotheses (all at 2 false episodes per symbol-day on the untouched TEST minutes)
| ID | Statement | Pass |
|---|---|---|
| H-S1, H-S2, H-S3 | as in S4 | as in S4 |
| H-S6, H-S7 | as in S4, with the fixed level chosen on CAL | as in S4 |
| H-S8 | each of F1 to F6 scored by models that never saw it | above the best simple rule in at least 4 of 6 |
| H-S9 | F8, which no model was ever shown: the fused score finds more than the best simple rule on F8 | lower end of the 95% interval of the difference over days > 0, version A |
| H-S10 | the monthly refresh still helps after DEV: refreshed against the score without refresh, all events of version A | lower end of the 95% interval > 0 |

- The simple rules are only comparisons and are not part of the score.
- "Best simple rule" is chosen on TEST itself, for each comparison, which favours the rules.
- Everything is reported, also what fails. Nothing is changed after opening: no second candidate, no other level, no removed family.
- Protocol M6 (few confirmed examples) is not part of this opening. If it passes on DEV, its own comparison looks at the TEST events a second time; it is then reported separately and cannot change the numbers here.
- On DEV H-G1 and H-S4 passed, H-G2 and H-N1 failed. They are not tested again.

## 4. Order of work
1. Build the F8 days (Colab, CPU). Nothing is scored.
2. `models test_months` (GPU).
3. `score test`: features of the planted TEST days are built only now; result to `result_test.json`. The first start is noted in `test_started.json`. A stopped run goes on with the same settings; other settings are refused.
4. Released model version for the live service: the models of 1 December 2026, trained in the same run, with the frozen fusion and levels. Its days are after TEST, so it has no recall number of its own.

## 5. Placebo check before TEST
Written: 2026-12-27, after the same check failed for the order-book detector (protocol L2, section 5) and before it was run for this score. TEST is still closed.
Why here too: every model of the score learned from planted events. If a model reacts to the act of planting and not to the pattern, its recall means nothing.
- **What is planted:** the DEV events of version A once more, at the same places, but tiny: in every minute of the event 2% (or 20%) of the trades and of the volume of a usual minute of that day, and a price move of at most 2% (20%) of the usual one-minute move (`configs/placebo.yaml`).
  The trades are a random choice of the original ones. Duration and place do not change. As in L2, the size is measured on what is usual and not on the event itself: 2% of a large sweep would still be more than a usual minute.
  This was changed on the made-up test market, before any real minute was scored.
- **How it is scored:** the refreshed score, every day by the models of its month, with the limit of 2 false episodes per symbol-day on the untouched DEV minutes.
- **Chance:** the share of the same places where the untouched day is above the limit.
- **Rule, the same as in L2:** at 2% the score may find at most chance + 0.05. If it finds more, `score test` refuses to start. The 20% row has no rule; it shows how recall grows with size.
- If the check fails, nothing is relaxed. The cause is measured on DEV and repaired in a new, written round.
- **Limits:** the check looks for reactions to tiny events. It cannot show that a full-size planted event looks like a real one; the real pumps (V2) are there for that. The normal sample of a month is also built from DEV minutes, so the limit is a little favourable, as in M4.

## Result
**Placebo check (2026-12-28, DEV): passed.** Found / by chance:

| Strength | All | F1 | F2 | F3 | F4 | F5 | F6 |
|---|---|---|---|---|---|---|---|
| 0.02 | 0.013 / 0.013 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.04 / 0.04 | 0.04 / 0.04 | 0.00 / 0.00 |
| 0.2 | 0.125 / 0.013 | 0.19 / 0.00 | 0.30 / 0.00 | 0.00 / 0.00 | 0.04 / 0.04 | 0.08 / 0.04 | 0.15 / 0.00 |

**TEST (opened once, 2026-12-28 08:37 UTC): H-S1, H-S2, H-S3, H-S6, H-S8, H-S9 and H-S10 passed, H-S7 FAILED** (19 of 28 symbol-months inside the band, 68% instead of at least 80%).
Fused recall 0.887 on A, 0.912 on B, F8 0.906 and 0.956. All numbers: `results/S4_test.md`.

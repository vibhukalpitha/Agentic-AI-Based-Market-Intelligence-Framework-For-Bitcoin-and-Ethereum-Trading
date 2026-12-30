# S6 second rehearsal on the 52 real pumps of 2019 (run 2026-12-29)
Code 19eb245, model version 2026-12-01, settings 6d1686928030. **Development data, no validation.** Rules: `protocols/V2_real_pumps.md`, "Repair round 1", written before the run. Numbers copied from the output of the author's Colab run. All 52 pumps have a longer history.

## A. Fewer false alerts allowed (false episodes per coin-day)
| Detector | 2 | 1 | 0.5 | 0.2 | 0.1 |
|---|---|---|---|---|---|
| **Integrity Score** | 1.000 | 1.000 | 0.962 | 0.885 | 0.750 |
| price only | 0.981 | 0.942 | 0.923 | 0.827 | 0.788 |
| xgboost | 1.000 | 1.000 | 1.000 | 0.962 | 0.923 |
| sequence_known | 1.000 | 1.000 | 0.981 | 0.981 | 0.962 |
| autoencoder | 0.962 | 0.865 | 0.000 | 0.000 | 0.000 |
| comovement | 0.096 | 0.077 | 0.058 | 0.038 | 0.000 |
| sequence_unknown, feature_graph | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| XGBoost, planted events only | 0.846 | 0.750 | 0.558 | 0.519 | 0.327 |
| transformer, planted events only | 0.635 | 0.385 | 0.327 | 0.154 | 0.019 |

**By the rule, H-V2 is asked at 0.2** (price only 0.827, the first at or below 0.9). The score is 3 pumps better there and 2 pumps worse at 0.1. With 52 pumps neither says much; the later pumps may well not show a difference.
The two known-pattern detectors alone are better than the whole score on pumps: the other four add noise on such coins. They are in the score for patterns nobody has shown it. No part is exchanged, the score is frozen since TEST.

## B. Detectors that find nothing
| Detector | Quiet minutes at the largest value | Empty minutes before them | Before the others |
|---|---|---|---|
| feature_graph | 99.5% | 59% | 30% |
| sequence_unknown | 74.7% | 58% | 64% |
| autoencoder | 1.6% | 36% | 60% |

**The explanation "empty minutes" was only half right, so by the rule it does not hold.** It fits feature_graph. For sequence_unknown the minutes at the top have *fewer* empty minutes before them than the others.
What is certain: both call almost every minute of a small coin as unusual as they can, so they cannot tell a pump from a quiet minute there. They learned "normal" from BTC and ETH only. That this is the reason for sequence_unknown is likely and not tested.
Limit of the system: **these two detectors are for BTC and ETH and must not be used for thinly traded coins.** The autoencoder has the same problem at small budgets.

## C. The ALERT level of the product
| Score | Share of the week asked for | ALERT at the pump | WATCH or ALERT | Chance | ALERT episodes per quiet day | Traded minutes without an answer |
|---|---|---|---|---|---|---|
| **Integrity Score** | 0.1 | **0.904** | 0.942 | 0.019 | **0.47** | 0.0% |
| price only | 0.1 | 0.981 | 0.981 | 0.032 | 1.40 | 0.0% |
| Integrity Score | 0.5 (as released) | 0.019 | 0.019 | 0.006 | 0.02 | 96.0% |
| price only | 0.5 | 0.019 | 0.019 | 0.006 | 0.02 | 96.0% |

- **By the rule, H-V6 uses 0.1**: with 0.5 the service gives no answer in 96% of the traded minutes of such coins.
- At the released level the score raises ALERT at 47 of 52 real pumps, with about one false ALERT episode in two quiet days. We had expected more than two per day; that was wrong.
- Price only finds 4 pumps more with three times as many alerts on quiet days. The two are not at the same number of false alerts here, so this is no comparison of quality.
- For BTC and ETH nothing changes: they trade every minute.

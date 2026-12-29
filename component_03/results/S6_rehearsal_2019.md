# S6 rehearsal on the 52 real pumps of July to December 2019 (run 2026-12-29)
Code 602f845, model version 2026-12-01, settings 6d1686928030. **Development data, no validation:** some choices of the project were made on these pumps. The pumps from 2020 onward stay closed. Numbers copied from the output of the author's Colab run.
52 pumps, 32 coins, 18 pumps on coins without a pump in the training.

| Detector | Recall at 2 false episodes per coin-day | Limit set for each coin alone |
|---|---|---|
| **Integrity Score** | **1.000** (chance 0.038; new coins 1.000) | 0.942 |
| xgboost | 1.000 | |
| sequence_known | 1.000 | |
| autoencoder | 0.962 | |
| comovement | 0.096 | 0.250 |
| sequence_unknown | 0.000 | 0.000 |
| feature_graph | 0.000 | 0.000 |
| size of the one-minute price move alone | 0.981 | |
| XGBoost, planted events only | 0.846 [0.755, 0.927] | |
| transformer, planted events only | 0.635 [0.510, 0.759] | |

| ID | Result here |
|---|---|
| H-V1 score above chance | would pass: +0.930 to +0.987 |
| H-V2 better than price only | **would fail**: +0.019 [0.000, +0.068] |
| H-V3 not worse than price only | would pass |
| H-V4 models that saw planted events only | would pass, both |
| H-V5 names of real pumps | would pass: all 40 shown names are "Pump-and-dump-like"; 12 of 52 get "no clear match" |

First alert: median 0.5 minutes before the announced minute (the window starts 5 minutes before). Names of the false alerts of the quiet days (312): 178 no clear match, 93 pump-like, 36 unusual-hour-like, 5 slow-drift-like. Whether some of them were unlisted pumps is unknown.

**Only an alarm for volatility? (V3, TEST minutes, descriptive).** The most volatile 1% of the hours hold 10.0% of the ALERT minutes of BTC (price rule 16.3%) and 12.3% of ETH (price rule 19.0%). Volatile hours get more alerts than their share, but about nine of ten ALERT minutes lie outside them.

## What we read from it
1. **Names work on real pumps.** No repair.
2. **One limit per coin is not better** (0.942 against 1.000). That idea is dropped.
3. **The comparison with the price rule is too easy.** With two false episodes per day nearly everything finds nearly every pump, so no detector can be shown to be better.
4. **Two detectors find nothing, not even their chance share.** Likely reason: earlier empty minutes are filled with "usual", which looks unusual to them on thin coins, so many quiet minutes share the largest possible rank and nothing can exceed the limit. Not checked yet.
5. **The ALERT level of the product was not tried.** The limit used here is made for the test.

3 to 5 are asked in the second rehearsal: `protocols/V2_real_pumps.md`, "Repair round 1".

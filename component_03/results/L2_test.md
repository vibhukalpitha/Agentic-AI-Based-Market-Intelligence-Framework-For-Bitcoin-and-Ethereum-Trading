# TEST of the order-book detector (protocol L2), opened once
Opened 2026-12-29, Colab CPU, code b327fc2, settings 1b0bc7785465. Arm `mixed`, candidate SEQ (transformer, known patterns), as frozen on TUNE.
48 untouched coin-days of BTC and ETH, August to November 2026, 576 planted events per version. Recall at 2 false episodes per coin-day. Nothing is changed after it.

| Detector | Recall (95% CI) | O1 spoofing | O2 layering | O3 liquidity pull |
|---|---|---|---|---|
| **SEQ (chosen)** | **0.840** [0.80, 0.88] | 0.786 | 0.802 | 0.932 |
| XGBoost | 0.535 [0.48, 0.59] | 0.568 | 0.307 | 0.729 |
| output that never saw a pattern | 0.101 | 0.010 | 0.021 | 0.271 |
| scan | 0.003 | 0.000 | 0.010 | 0.000 |
| best simple rule | 0.005 | 0.010 | 0.005 | 0.000 |

| ID | Measured | Verdict |
|---|---|---|
| H-O1 | +0.835 [+0.797, +0.870] against the best simple rule | passed |
| H-O2 | left-out patterns above the best rule in 3 of 3: O1 0.188 (+0.177 [0.12, 0.24]), O2 0.391 (+0.385 [0.32, 0.46]), O3 0.057 (+0.057 [0.03, 0.09]) | passed |
| H-O3 | planted in another way: 0.776 against 0.840 (O1 0.740, O2 0.698, O3 0.891) | passed |

1 / 2 / 4 false episodes per day: 0.783 / 0.840 / 0.873. BTC 0.889, ETH 0.792. Median delay 1 second. Smallest third of the sizes: O1 0.703, O2 0.594, O3 0.859.
With the limit set on TUNE, as a live service has it: 0.821 at 1.54 false episodes per coin-day.

## What it means, and what it does not
- Shown patterns are found well, also on later months and when they are planted in another way. The honest opponent is XGBoost (0.535), not the simple rules, which find almost nothing at this budget.
- **H-O2 passed by its rule, but that rule is weak:** beating a rule that finds nothing is easy. Patterns nobody showed are still mostly missed: 81% of spoofing, 61% of layering and 94% of liquidity pulls. "Finds unseen order-book patterns" may not be claimed.
- The recall is higher than on TUNE (0.767). TEST was not used for any choice; the months simply differ.
- All events are planted. No public list of proven spoofing on BTC or ETH is known, so nothing here shows that a real alert is spoofing.
- The detector gives one score for the three patterns together. It does not say which of them it is.
- The strongest seconds of untouched days are not checked. One of them, ETH on 2026-09-04 at 12:30:05 UTC, a Friday, is the usual minute of the US jobs report; news would be the likely reason, not manipulation.

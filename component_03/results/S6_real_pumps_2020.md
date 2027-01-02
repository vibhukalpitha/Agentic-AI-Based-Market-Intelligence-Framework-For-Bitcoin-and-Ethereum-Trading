# Real pumps from 2020 onward (protocol V2): opened once, 2027-01-02 08:53 UTC
Colab CPU, code 72a780f, model version 2026-12-01, settings a526cd3a5548, pump lists dea5e0b3664f, names bd59480295b4 at 0.1. Numbers copied from the output of the author's run. Nothing may be changed after it.
No model, limit, rule or choice had seen a pump after 2019. They are on small coins against BTC, not on BTC or ETH.

## Result
| ID | Statement | Main list (decides) | Only in the two other lists |
|---|---|---|---|
| H-V1 | the score reacts to real pumps, minus chance | **passed**, +0.887 to +0.960 | +0.672 to +0.807 |
| H-V2 | better than price only at 0.2 false episodes per coin-day | **passed**, 0.847 against 0.000, see "The 0.000 of price only" | |
| H-V3 | not clearly worse than price only at 2 | **passed**, 0.983 against 0.949 | 0.799 against 0.707 |
| H-V4 | models that saw only planted events find real pumps, minus chance | **passed**: XGBoost +0.554 to +0.723, transformer +0.283 to +0.462 | +0.227 to +0.398, +0.019 to +0.111 |
| H-V5 | the shown names are right | **passed**: 70 of 70 | 61 of 61 |
| H-V6 | ALERT level of the product, minus chance | **passed**: 0.941, chance 0.028, +0.863 to +0.953 | 0.736, chance 0.029, +0.629 to +0.772 |
| H-V7 | better than price only at 0.2, on the other lists | | **passed**, 0.609 against 0.000, +0.521 to +0.686, the same remark |

## Found at 2 false episodes per coin-day
| Detector | Main list, 118 pumps on 52 coins (95% CI) | 41 on coins not in the training | Chance | Other lists, 174 pumps on 79 coins (95% CI) | Coins not in the training | Chance |
|---|---|---|---|---|---|---|
| **Integrity Score** | **0.983 [0.955, 1.000]** | 0.976 | 0.056 | **0.799 [0.723, 0.858]** | 0.720 | 0.052 |
| xgboost | 0.992 [0.972, 1.000] | 0.976 | 0.048 | 0.822 [0.751, 0.877] | 0.747 | 0.057 |
| sequence_known | 0.983 [0.955, 1.000] | 0.976 | 0.040 | 0.810 [0.735, 0.869] | 0.747 | 0.046 |
| autoencoder | 0.949 [0.907, 0.984] | 0.902 | 0.071 | 0.707 [0.632, 0.771] | 0.600 | 0.084 |
| comovement | 0.144 [0.088, 0.204] | 0.073 | 0.051 | 0.092 [0.045, 0.147] | 0.080 | 0.027 |
| sequence_unknown, feature_graph | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| XGBoost, planted events only | 0.678 [0.600, 0.753] | 0.634 | 0.040 | 0.356 [0.271, 0.437] | 0.347 | 0.040 |
| transformer, planted events only | 0.407 [0.321, 0.495] | 0.439 | 0.037 | 0.092 [0.054, 0.132] | 0.080 | 0.027 |
| price only | 0.949 [0.892, 0.987] | 0.902 | 0.048 | 0.707 [0.616, 0.781] | 0.627 | 0.052 |

- By year, main list: 2020 105 pumps, 0.981; 2021 13 pumps, 1.000. Nothing of 2022 or later has complete files there.
- First alert: median 0 minutes after the announced time.
- With a limit for each coin alone the score and price only are equal on the main list (0.975 both); on the others 0.833 and 0.759.
- Per list (a pump can be in several), score and price only. Main: Sapienza 118, 0.983 and 0.949; Hu 95, 0.979 and 0.937; PumpSense 96, 1.000 and 0.958. Others: Hu 140, 0.757 and 0.671; PumpSense 77, 0.974 and 0.922.
- 120 pumps were listed in the main part and 200 in the other; 28 had no complete files on Binance (2 and 26).

## The 0.000 of price only (read before quoting H-V2 or H-V7)
The two hypotheses passed by the rule that was written before. But "0.847 against 0.000" must **not** be read as "the price rule finds nothing": at 2 false episodes it finds 0.949.
Every feature is cut at 20 times its usual size (`configs/features.yaml`), and the price rule was measured on the cut value. If quiet days of these coins reach the cut more often than 0.2 times a day, no limit is left that a pump could pass, and the rule finds exactly nothing. Our score does not have this problem because it joins several signals.
That this is the reason is very likely and was not measured in the opening. It was not foreseen: on the pumps of 2019 the same rule found 0.827 and 0.378 at 0.2.
A check after the opening measures the price rule **without** the cut (protocol V2, "After the opening"). It decides nothing and replaces nothing.

## Names and false alerts
- Of 116 found pumps of the main list 70 got the name "pump-and-dump-like" and 46 "no clear match". Of 139 others 61 and 78. No wrong name was shown.
- ALERT episodes per quiet day: 0.80 and 1.18, on thinly traded coins.
- False alerts of the quiet days, main list: pump-and-dump-like 169, unusual-hour-like 69, slow-price-drift-like 47, liquidity-sweep-like 3, no clear match 420. Others: 297, 112, 68, 5, 562. So 24% and 28% of them also carry the pump name. **The name alone does not prove a pump.** Some may be pumps that no list holds; we cannot tell.

## Is it only an alarm for volatility? (BTC and ETH, TEST, no verdict)
| Coin | ALERT minutes | Share of time in stress hours | ALERT minutes in stress hours | Price rule, as many minutes |
|---|---|---|---|---|
| BTCUSDT | 2682 | 1.0% | 10.0% | 16.3% |
| ETHUSDT | 2420 | 1.0% | 12.3% | 19.0% |

About nine of ten ALERT minutes lie outside the most volatile 1% of the hours. Inside them alerts are still ten times more frequent than elsewhere on average, less than for the price rule.

## What we may say
- "On 118 real, publicly announced pumps that the system had never seen, it reacted to 116, with a chance level of 6%." On weaker pumps of two other lists: 139 of 174.
- Learning from planted events alone carries over to real pumps, but much weaker; on the other lists the transformer trained that way is only just above chance.
- The known-pattern detectors alone are as good as the whole score here. The other detectors are there for patterns nobody has shown the system; two of them cannot be used on thinly traded coins (known since 2019).
- It does **not** show that manipulation of BTC or ETH is found, nor anything about other kinds of manipulation.

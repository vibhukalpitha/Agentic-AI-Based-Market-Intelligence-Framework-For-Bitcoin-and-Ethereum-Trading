# S7 Impact and recovery (protocol R1)
Run on 2026-12-28, Colab CPU, code 53ece79, settings 244ecb48bc5f. TEST = 1 October 2025 to 30 November 2026, measured once after the score was opened there.
Level = value of an indicator against its own baseline and its usual value at that hour; 1 is usual. Controls = matched quiet moments.

## How strong
| Indicator | Peak against controls, TEST | Log difference (95% CI), TEST | DEV |
|---|---|---|---|
| Volatility | **1.33 times** | 0.283 [0.241, 0.329] | 1.22 times |
| Volume | **1.55 times** | 0.438 [0.360, 0.515] | 1.39 times |
| Price move | **1.30 times** | 0.265 [0.221, 0.314] | 1.19 times |

1,639 alerts on TEST, 1,341 on DEV. Quiet random moments show no impact (V5): 0.964 [0.947, 0.981], 0.947 [0.918, 0.991], 0.982 [0.950, 1.012].

## How long until usual (Kaplan-Meier, TEST)
| | Median | within 15 / 30 / 60 min | not back when the watch ended |
|---|---|---|---|
| Alerts | **9 min** | 58% / 69% / 80% | 21% |
| Controls | 3 min | 74% / 83% / 90% | 6% |

DEV: alerts 8 min, controls 4 min. Single indicators on TEST: volatility 1, volume 2, price move 2 min; the 9 minutes are for all three together.
Leaving out the cases that did not come back would make recovery look 5 minutes [4, 6] too fast (H-R3).

| Impact level | Alerts | Median recovery |
|---|---|---|
| Low | 828 | 0 min |
| Medium | 597 | 25 min |
| High | 154 | 86 min, 49% not back when the watch ended |

| Evidence level | Alerts | Median recovery | Median length | Peak |
|---|---|---|---|---|
| LIMITED | 901 | 9 min | 1 min | 1.74 |
| MODERATE | 455 | 9 min | 3 min | 1.68 |
| STRONG | 283 | 12 min | 9 min | 2.09 |

Sensitivity, median minutes of the alerts for 1 / 3 / 5 calm minutes in a row: tolerance 10%: 6 / 13 / 24, 20%: 4 / 9 / 17, 30%: 2 / 7 / 12. The number depends on the definition; that alerts need longer than controls is seen on DEV and TEST.

## Order book (100 coin-days, 154 alerts, 765 quiet moments)
| Median peak | Volatility | Volume | Price move | Spread | Depth |
|---|---|---|---|---|---|
| Alerts | 1.65 | 2.07 | 1.82 | 1.00 | 1.05 |
| Quiet moments | 1.35 | 1.71 | 1.55 | 1.00 | 1.03 |

Spread and depth of BTC and ETH are not visibly disturbed at these alerts. Whether prices recover before the order book can therefore not be answered with these days.

## What it means, and what it does not
- An alert marks a moment with a real but moderate effect: about a third more volatility and half more volume than matched quiet moments, and three times as long until usual.
- Many alerts are over at once: the low half has a median of 0 minutes. The high ones (154) are the long ones. Part of this is there by construction, because a higher peak has further to fall.
- The score itself reacts to volume and price, so that alerts are loud is expected. The size and the duration are the result.
- The evidence level does **not** order alerts by impact in a useful way (H-R2 failed on DEV; 0.081 on TEST).
- An association is no cause. Volume may contain wash trades.

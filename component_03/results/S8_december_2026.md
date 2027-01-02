# December 2026 (protocol N2, section 4): opened once, 2027-01-02 07:50 UTC
Colab CPU, code 94a8690, model version 2026-12-01 (trained up to 30 November), settings b185f938a91d, days 0a7919b77124, choice of the names e01cfd38ae42. Nothing is changed after it.
The first 24 days of the month were already stored as bars since S1; no score, choice or training had used them.

| ID | Statement | Result |
|---|---|---|
| H-N5 | at least 50% of the alerts on the two new patterns get no name | **FAILED**: 34% (version 1: 24%) |
| H-N6 | at least 80% of the shown names of known patterns are right | passed: 99% |
| H-S11 | the score finds more of the new patterns than the best simple rule | **passed**: +0.844 [+0.750, +0.928] |

By the rule of the protocol **version 1 of the names stays in the system.** Version 1 of the ALERT level stays as well (round 2).

## Found at 2 false episodes per symbol-day, on the untouched minutes of December
| Version, patterns | Events | Integrity Score | max_z | price_only | isolation_forest | one_liner |
|---|---|---|---|---|---|---|
| A, new (F9, F10) | 160 | **0.912** | 0.019 | 0.031 | 0.013 | 0.069 |
| A, known (F1 to F6) | 160 | 0.938 | 0.237 | 0.150 | 0.206 | 0.056 |
| B, new | 160 | 0.969 | 0.013 | 0.025 | 0.013 | 0.081 |
| B, known | 160 | 0.919 | 0.163 | 0.169 | 0.169 | 0.069 |

Each pattern alone, score and best simple rule: marking the close 0.850 and 0.037 (B 0.950 and 0.037), floor or ceiling 0.975 and 0.100 (B 0.988 and 0.125).

## Names
| Version, patterns | Names of | Alerts | Get a name | Right of the named | Named and right |
|---|---|---|---|---|---|
| A, new | version 1 | 104 | 76% | no name is right | - |
| A, new | version 2 | 104 | 66% | no name is right | - |
| A, known | version 1 | 128 | 92% | 98% | 91% |
| A, known | version 2 | 128 | 80% | 99% | 79% |
| B, new | version 1 | 104 | 77% | no name is right | - |
| B, new | version 2 | 104 | 46% | no name is right | - |
| B, known | version 1 | 118 | 78% | 92% | 72% |
| B, known | version 2 | 118 | 52% | 97% | 51% |

- On DEV version 2 lost 1 point on known patterns; here it lost 12 (wash trading 70% to 37% named, pump and dump 95% to 75%). The distance check does not carry over well to a later month.
- In version A nearly all names given to the new patterns are "slow price drift" (60 of 79) and "unusual hour" (19 of 79). A name says which known pattern an alert **resembles**, not what it is.

## ALERT level on the untouched days (shown, no verdict)
BTC 1.31 times the planned share and 2.03 episodes a day; ETH 1.13 times and 2.00 episodes a day.

## What it means
- The score finds two patterns that nobody had shown it, in a month nobody had used. This is the strongest planted evidence for the detection of unseen patterns.
- The names cannot tell reliably that a pattern is unknown. H-N3 failed on TEST, the repair failed here. It is reported as a known weakness and there is no third round.
- Both patterns are planted and their sizes are design choices. F9 and F10 are two patterns, not all unknown ones.

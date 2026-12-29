# Protocol N1: which known pattern does an alert look like?
Written: 2026-12-28, before the code ran on any real minute. Settings: `configs/pattern.yaml`. Wanted by the author.

## Why
The Integrity Score says how unusual a minute is. It never says which pattern. This step comes **after** an alert and gives it the name of the closest known pattern, or "no clear match". Score, levels and states stay as frozen. The name never raises, hides or changes an alert.

## Is the library of similar moments enough?
It shows past moments of the same coin, and these have no family. Only planted TRAIN events have one. Two ways to use them are measured: a vote of the 5 nearest planted events, and a small classifier. The classifier is the one that can be released, because its input is the normalised trade features only. The learned space of the vote changes with every monthly model version, so its limits would have to be set again every month.

## Method (`src/c03/pattern/namer.py`)
- **Input:** last value and means over 5, 15 and 60 minutes, largest and smallest value of 15 minutes of every feature, and the hour of the day (F5 is defined by it).
- **Learns from:** all minutes of the 1,440 planted TRAIN events (version A), each event with the same weight; and 12,000 untouched TRAIN minutes, half of them very busy ones, as the class "none". Boosted trees, seven classes, five parts of whole days.
- **When is no name given?** For every pattern a conformal p-value is computed against events of the same pattern that the trees did not see ([Guan and Tibshirani 2022](https://arxiv.org/abs/1905.04396): prediction sets that can be empty; cross-conformal over the five parts). A name is given only if exactly one entry of the seven is left at the error rate alpha and it is a pattern. Nothing left = looks like none of them. Several left = cannot be told apart. Both are shown as "no clear match".
- **Which minute is asked:** the ALERT minute with the smallest p-value so far, the first one if several are equal.
- **Design choices:** the summary of the window, the seventh class, the order "alert first, then name".

## Words
"...-like pattern", never "is". F5 and F6 are unusual behaviour, not necessarily manipulation. Known patterns are planted from published descriptions, so a name means "resembles the described pattern".
**Liquidity:** a sweep (F4) can be seen in trades, so "liquidity-sweep-like" is possible now. "Liquidity stress", spoofing and layering need the order book: they come only from the order-book detector (protocol L2) and only after its own TEST. At our alerts the order book itself was not visibly disturbed (protocol R1, H-R4), so calling them liquidity stress would be wrong.

## Measured
Only planted events that raise an ALERT are asked, because a name is shown on alerts only.

| ID | Statement | Pass |
|---|---|---|
| H-N1 | shown names are right | at least 80% of the shown names |
| H-N2 | the classifier names better than the vote of the similar moments without learning, both forced to answer | difference, 95% interval over days above 0 |
| H-N3 | a pattern that was never shown gets no name | "no clear match" in at least half of the alerts of F8 (TEST) |
| H-N4 | the name does not depend on how our program plants events | right share of the shown names on version B at least 70% |

Also shown, without a verdict: how often a name is given; right names per pattern; the vote with the learned space; always naming the most frequent pattern; on DEV every pattern left out of the training in turn; which names the real alerts of untouched days get. For real alerts no truth exists.

**DEV** chooses alpha: the one with the most alerts that are named and right, among those with at least 80% right names. If none reaches 80%, no name goes into the system, and one repair round is allowed, written down before it runs.

## What TEST can and cannot count for
TEST was opened on 28 December for the score. This step was planned after that. No result about names was seen, and nothing here was set with TEST data, but the author and the program knew how often each family is **found** there. So:
- It counts as a check on later months that the classifier never saw, measured once after DEV has fixed everything.
- It does not count as a fresh, untouched test like the one of the score. The report has to say so.
- It says how well planted patterns are named, not whether a real alert was manipulation.
- The fresh check are the real pumps from 2020 onward (S6): there the right name of every event is known and unseen.

## Result
Not run yet.

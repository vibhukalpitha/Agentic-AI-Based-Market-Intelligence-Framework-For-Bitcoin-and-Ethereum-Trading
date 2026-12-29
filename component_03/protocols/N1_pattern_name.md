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

## Result (2026-12-29, Colab CPU, code cf0eca6, settings bd59480295b4)
DEV chose alpha 0.1: 94% of 140 alerts get a name and 96% of the names are right (0.05: 85% and 100%; 0.2: 80% and 96%). TEST was then measured once.

| ID | TEST | Verdict |
|---|---|---|
| H-N1 | 90% of 246 alerts get a name, 95% of the names are right | passed |
| H-N2 | everybody has to answer: classifier 95%, vote without learning 57%, difference [0.321, 0.441]; vote in the learned space 95%, always the most frequent pattern 22% | passed |
| H-N3 | only **25%** of the F8 alerts get "no clear match" (needed 50%). The others are called slow price drift (57) or unusual-hour activity (25) | **FAILED** |
| H-N4 | version B: 82% of 241 alerts get a name, 86% of the names are right | passed |

| Pattern, TEST | Alerts | Named | Right of the named |
|---|---|---|---|
| F1 pump and dump | 51 | 98% | 100% |
| F2 wash | 54 | 67% | 78% |
| F3 rush burst | 33 | 100% | 100% |
| F4 sweep | 44 | 100% | 93% |
| F5 contextual | 37 | 84% | 100% |
| F6 drift | 27 | 100% | 100% |

DEV, a pattern left out of the training still gets a (wrong) name: F1 42%, F2 74%, F3 36%, F4 100%, F5 92%, F6 33%.

| Real alerts of untouched days | DEV (1,341) | TEST (1,639) |
|---|---|---|
| Pump-and-dump-like | 163 (12%) | 236 (14%) |
| Wash-trading-like | 0 | 1 |
| Rush-order-burst-like | **431 (32%)** | **25 (2%)** |
| Liquidity-sweep-like | 18 | 11 |
| Unusual-hour-activity-like | 18 | 29 |
| Slow-price-drift-like | 285 (21%) | 408 (25%) |
| No clear match | 426 (32%) | 929 (57%) |

**What it means**
- Among the six known patterns the name is good. **For a pattern it does not know, the name is usually wrong.** The classifier has to be read as "the closest of six", not as "one of the six".
- Finding something new is the work of the Integrity Score: it finds 91% of F8 (`results/S4_test.md`). The name cannot say that something is new.
- The vote in the learned space is as good on TEST when everybody has to answer. The classifier stays for the reason written above: its input does not change with every monthly version.
- The names of real alerts are no result about the market. Pump-and-dump-like names on 14% of the BTC and ETH alerts are far more likely strong ordinary price moves than pumps. The share of rush bursts fell from 32% to 2% between DEV and TEST; why was not looked at. No count or trend of names is shown or claimed.

**Release**
- The rule for release was the 80% on DEV. It is met, so the names go into the system. H-N3 was no condition for release, but it limits the wording.
- Alpha, classes and trees stay as they are. TEST has been used, so a repair for unknown patterns could not be tested honestly on F8 again.

**Wording on the dashboard**
- Text: "Closest known pattern: Pump-and-dump-like". Never "detected", "identified" or "type of manipulation".
- Beside it, always: "Closest of six known patterns. The real cause can be different."
- "No clear match" is shown as it is. It must not be explained as "new type of manipulation", and a name must not be explained as "no new type".
- No percentage, no confidence and no statistics of names.

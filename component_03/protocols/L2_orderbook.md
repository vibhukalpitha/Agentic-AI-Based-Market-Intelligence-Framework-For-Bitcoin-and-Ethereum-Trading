# Protocol L2: spoofing and liquidity manipulation from the order book
Written: 2026-12-27, before the order book days were built. The author sees both as main known patterns, and the proposal names them.
The trade models cannot see them, because orders that are cancelled never become trades. Order books exist only from 2025-06-28, after TRAIN and DEV of the trade models, so this is a **separate detector** with its own split.

## 1. Data
- CryptoHFTData, Binance spot, BTCUSDT and ETHUSDT: every change of a price level, ten messages per second. No single orders and no accounts: a finding means "looks like spoofing", never "this person did it".
- The files are not passed on (terms of the provider): only results are kept in git.
- Most files have no snapshot. **Trial of 2026-12-27:** in an hour with a snapshot, the book from 15 minutes of updates had the same best bid and ask in 100% of the seconds and a median depth error below 0.01%, for both coins.
  On a whole day without snapshot (BTC, 2026-03-10) the last trade was within 0.02% of the rebuilt middle price in 99.3% of the seconds, and no message was missing. The rules (99%, 5%, 99%) were written into the cell before it ran: passed.
- **Days:** the time from 2025-07-01 to 2026-11-30 is cut into 90 equal parts and one random day is taken from each, for both coins (`configs/orderbook.yaml`, fixed seed). A day with a missing hour is replaced by another random day of the same part.
- **Split in time:** TRAIN to 2026-05-31, TUNE June and July 2026, TEST August to November 2026.
- Kept per second: best prices, volume waiting in six distance groups per side, volume added and taken away in each group, the largest level and its distance, number of messages. Nothing smaller than one second is kept.
- Quality limits per day are in the config, set before the build. Days below them are listed and left out.
- These days overlap CAL and TEST of the trade models in time. No trade score is computed on them here and nothing learned here goes into the trade models, so their TEST stays closed.

## 2. Patterns, planted into real books
There are no labelled cases, so known patterns are planted into the real seconds, as in [arXiv 2508.17086](https://arxiv.org/abs/2508.17086), who plant spoofing into books with five levels.

| Pattern | What is planted |
|---|---|
| O1 spoofing | one large volume waits at a small distance on one side, stays for a short time and is cancelled; meanwhile trades on the other side |
| O2 layering | the same volume spread over several prices of one side, cancelled together |
| O3 liquidity pull | one side is emptied close to the price for a short time and comes back later |

Ranges, fixed on 2026-12-27 before any day was built (`configs/orderbook.yaml`, `plant`). Sizes are relative to the median depth of the same side within 2 basis points in the hour before.

| | O1 spoofing | O2 layering | O3 liquidity pull |
|---|---|---|---|
| Size | 1 to 8 times the usual depth | the same, over 3 to 8 prices | 50% to 95% of the volume disappears |
| Distance from the middle price | 0.5 to 5 basis points | 0.5 to 10 | everything up to 2, 5 or 10 |
| Time | 3 to 60 s, repeated 1 to 5 times | the same | 5 to 120 s, back within 1 to 10 s |

- The real order on the other side is a tenth of the fake volume. Both US cases described [here](https://media.crai.com/wp-content/uploads/2022/09/06120410/CRA-Finance-Insights-Layered-Orders-September_2022.pdf) have this ratio (40 against 4 lots over up to 8 orders; 20 against 2 lots over 4 prices).
- No paper that was read gives measured times or distances for crypto spoofing, so these ranges are **design choices**, wide on purpose. Results are also shown by size and by time.
- 12 events per coin-day, at least 30 minutes apart, none in the first hour. The same day without events measures the false alerts.
- If the market reaches a planted price, the planted order is traded and the event ends there.

 The market does not react to a planted order. This makes planted events harder to see than real ones that move the price, and it is a limit.

## 3. Detectors and rules
1. Simple rules first: largest level against its usual size, one-sidedness of the depth, share of added volume that is cancelled. Then XGBoost and the sequence transformer of M2, and the scan of M5 without any pattern.
2. Measured as in M1: share of events found at 2 false episodes per symbol-day on days without planted events, with intervals over days.
3. **H-O1:** the best learned detector finds more events than the best simple rule (paired, 95% interval above 0, TEST).
   **H-O2:** each pattern that was left out of training is found more often than by the best simple rule, for at least 2 of the 3 (TEST).
4. Everything is chosen on TUNE. TEST is opened once.
5. In the Integrity Score the order book is one more channel that shares the same budget of false alerts. When there is no order book, the score works as before.

## 4. Details, fixed on 2026-12-27 after the days were built and before any planted event was scored
- **Days:** 180 coin-days were built, 178 keep the quality limits. 2026-04-12 is left out for both coins (missing messages, price follows in 92% and 89% of the seconds). TRAIN 110, TUNE 20, TEST 48 coin-days.
- **Features** (`src/c03/orderbook/features.py`): 32 numbers per second, all relative to the median of the hour before: depth in six distance groups, largest level, volume added and taken in three groups for both sides, messages, moves of the best price, spread, price move. The first hour of a day only fills this median.
  Every second is judged once from the side of the bids and once from the side of the asks; the larger score counts.
- **Simple rules:** largest level; one-sidedness of the depth; volume that came and left again within 60 seconds; and, added here, an emptied side. The fourth rule makes H-O1 and H-O2 harder, because it is made for liquidity pulls.
  "The best simple rule" is the one rule with the highest recall over all patterns on TUNE. All four are shown for every pattern.
- **Training:** TRAIN days only, with planted events in four copies of every day at different places. XGBoost with the settings of M1 on the newest second and the last 10 and 60 seconds. The transformer of M2 over 240 seconds, two seconds per step, so it can be trained without a GPU.
  Its second output and the scan of M5 never see a pattern. Three seeds; the score is their mean. For H-O2 one more model of each kind is trained without each pattern (one seed).
- **An event is found** when a second between its start and 10 seconds after its end is above the limit. Alerts at most 60 seconds apart are one episode. The limit gives 2 false episodes per coin-day on the untouched days of the same split.
- **Choice on TUNE:** six fixed combinations (`configs/orderbook_detector.yaml`). The one with the highest mean of the recall for shown patterns and the recall for patterns left out of training is frozen.
- **TEST** is opened once, after that. It also shows what happens with the limit set on TUNE, as a live service would have to do it.
- **Limits:** untouched days may hold real spoofing, which then counts as a false alert. Sizes of planted events and the features both use the depth of the hour before, which helps the detectors.

## 5. Checks before TEST, written on 2026-12-27 after the TUNE table and before they ran (`python -m c03 orderbook check`)
TUNE gave the transformer 0.908 and every simple rule at most 0.013, the scan 0.000. That is a large gap, so before TEST is opened:
1. **Rules:** their recall is also shown at 10, 50 and 200 false episodes per day, with the number of untouched seconds that share the largest value a rule can give. A rule or a scan that reaches its upper end many times a day cannot be set to 2 false episodes.
   The real comparison is therefore XGBoost, a learned model with the same numbers; its paired difference is reported beside H-O1. The rules stay as they are.
2. **Placebo:** the same events are planted again with 0.02, 0.2 and 0.5 of the usual depth (or of the pulled share). With 0.02 almost nothing is there. If more than chance + 0.05 of these are found, the detector sees the planting and not the pattern, and **TEST stays closed**.
3. **Unseen patterns:** O1 and O2 are alike, so leaving out one of them while the other is shown is a mild test. O3 is the only really different pattern, and SEQ found 0.000 of it when it was left out, while the output that never saw any pattern found 0.225.
   One more candidate is therefore compared: SEQ_U, the known-pattern output and the unknown-pattern output as two channels that share one budget. It replaces SEQ if its mean on TUNE is at least 0.02 higher. No other candidate follows.

## 6. Repair round 1 (written 2026-12-27, after the placebo check had failed and before anything of this section was run)
The placebo check failed (see Result): 8.7% of the events with 0.02 of the usual depth were found, by chance 0%. TEST stays closed.
Only O1 and O2 are affected, and how often they are found hardly depends on the size between 0.02 and 0.2. O3, which only scales what is there, is never found at 0.02.

**Suspected cause, not proven.** The planted size is relative to all volume within 2 basis points, but the detector sees every distance group relative to its own usual depth. Some groups are usually almost empty. There even a tiny order is many times the usual depth.

1. **Diagnosis first** (`orderbook diagnose`, TUNE, detector before the repair): recall by the share of the group's usual depth; recall when only depth, only flow, only the largest level or only the message count is changed; recall when nothing but the message count is planted.
   The suspicion holds if at size 0.02 events above 2 times the group's usual depth are found at least three times as often as those below 0.5. If it does not hold, this is reported, and the repair below still runs, because its second part does not depend on the cause.
2. **Repair of the numbers:** a distance group is compared with its own usual depth plus 0.1 of the usual depth near the price. 0.1 is a design choice.
3. **Repair of the training:** one more copy of every TRAIN day with events of 0.01 to 0.2 of the usual depth (or of the pulled share), labelled normal. Sizes between 0.2 and the smallest shown pattern are not used, because it is not clear what they are.
   The placebo check then tests something the detector was taught. It stays necessary, but passing it is weaker evidence than it would have been the first time. That is why point 4 is added.
4. **Another way of planting (version B), never used in training:** the same patterns and ranges, but the volume is built up in steps, changes every second, has unequal parts and follows the price every 5 to 15 seconds; a pull is gradual; the real order is split in three.
   **H-O3:** the chosen detector finds at most 0.10 fewer events of version B than of version A (TEST; TUNE is shown).
5. Everything else stays: days, split, patterns, sizes, candidates, the way to choose, H-O1, H-O2, and the placebo rule (at most chance + 0.05 at size 0.02). All models are trained again, results go to a new folder (`models/orderbook_repair1`).
6. If the placebo check fails again, the order-book detector is reported as failed and TEST stays closed. There is no weaker rule and no second repair without a new written round.

## 7. Repair round 2 (written 2026-12-28, after the diagnosis and before anything of this section was run)
**The cause was a mistake in the planting, and section 6 suspected the wrong thing.** Diagnosis on TUNE, size 0.02, share found (80 events each):

| Changed in the untouched day | O1 | O2 | O3 |
|---|---|---|---|
| everything | 0.138 | 0.125 | 0.000 |
| only depth, only flow, or only the largest level | 0.000 | 0.000 | 0.000 |
| only the message count | 0.138 | 0.125 | 0.000 |
| volume of zero, message count only | 0.138 | 0.125 | 0.000 |

- At size 0.02 only one event was above half of its group's usual depth, and events in thin groups were not found more often. The suspicion of section 6 does not hold.
- `plant.py` added one message whenever a planted order appeared or was cancelled. The real feed bundles all changes into about ten messages per second, so a real order adds none. The detectors learned this extra count as a sign of planting.
- O3 never added a message, which is why it was never found at 0.02.
- **All recall numbers for O1 and O2 before this round contain this trace and are not used as results.** This includes the TUNE table, the comparison with XGBoost and version B as written in section 6.
- Repair round 1 was started and is given up without a result: it kept the trace, so passing its placebo check would have meant nothing.

**What changes**
1. Planting leaves the message count alone, in both versions. A test checks that planting a volume of zero changes no number at all.
2. The two changes that rested on the wrong suspicion are taken out: the floor for thin groups, and the tiny events labelled normal. The placebo check is therefore again about something the detector was never taught.
3. Version B and **H-O3** stay as in section 6, point 4.
4. Everything else stays: days, split, patterns, sizes, features, candidates, the way to choose, H-O1, H-O2, and the placebo rule (at most chance + 0.05 at size 0.02). All models are trained again, results go to `models/orderbook_repair2`.
5. If the placebo check fails again, the detector is reported as failed and TEST stays closed until a new round is written.

## 8. Improvement round (written 2026-12-28, after the TUNE table of round 2 and before anything of this section was run; TEST is closed)
Round 2 passed the placebo check with honest but modest numbers: 0.642 for shown patterns and only **0.079 for patterns left out of training**. Finding patterns nobody showed is a main aim of this work.
Two reasons are suspected. The transformer was kept small so that it could train without a GPU. And when a pattern is left out, a model learns the exact mix of numbers of the shown ones: without O1 it finds 7.5% of O1, although O2 is alike.

| Arm (`configs/orderbook_detector.yaml`, `arms`) | What is different |
|---|---|
| `base` | the transformer of round 2, but three seeds instead of one for every left-out pattern, so that all arms are compared in the same way |
| `big` | twice the width, four layers instead of two, twice the training steps |
| `mixed` | `big`, and in half of all training stretches, planted and normal alike, one or two of five groups of numbers (own depth, own largest level, own flow, other side, market) come from another normal stretch. No single group is enough any more. The generic disturbances also change whole groups. |

- XGBoost, the scan and the rules stay as they are; their stored scores are used again. Days, planting, patterns and sizes do not change.
- For every arm the six candidates are compared on TUNE as before (mean of shown and left out).
- **Rule:** the arm with the highest mean replaces round 2 if it is at least 0.02 above `base`. Otherwise round 2 stays as it is frozen.
- The checks of section 5 run again for the new arm. If its placebo check fails, round 2 stays. No other arm is tried after that.
- TUNE has now been used several times, so its numbers are optimistic. TEST decides, once. This is the last round before TEST.
- Note of 2026-12-28: the free Colab GPU ran out after arm `base` and 10 of the 12 transformers of `big`, before any arm was scored. The rest is trained on Kaggle (T4 as well) with the same settings; the finished models are taken along and not trained again. The days of TEST are not sent there.

## Result
**TUNE (2026-12-27, settings 44e57379ea62, 20 coin-days, 240 planted events, 2 false episodes per coin-day; TEST closed)**

| Candidate | Shown | Left out | Mean |
|---|---|---|---|
| XGB | 0.742 | 0.142 | 0.442 |
| **SEQ (chosen)** | 0.908 | 0.383 | 0.646 |
| BOTH | 0.921 | 0.308 | 0.615 |
| BOTH_U | 0.904 | 0.304 | 0.604 |
| BOTH_US | 0.896 | 0.267 | 0.581 |
| BOTH_S | 0.879 | 0.154 | 0.517 |

| Pattern | SEQ | XGBoost | Unknown output, never shown a pattern | SEQ, pattern left out | Best rule |
|---|---|---|---|---|---|
| O1 spoofing | 0.975 | 0.512 | 0.425 | 0.625 | 0.013 |
| O2 layering | 0.975 | 0.938 | 0.613 | 0.525 | 0.013 |
| O3 liquidity pull | 0.775 | 0.775 | 0.225 | **0.000** | 0.013 |

SEQ: 95% interval 0.87 to 0.95; 0.887, 0.908 and 0.925 at 1, 2 and 4 false episodes; 0.908 for both coins; median delay 1 second. Weakest: small pulls (0.519).
The scan finds nothing here. H-O1 and H-O2 would pass on TUNE; only TEST decides.

**Checks of section 5 (2026-12-27, TUNE): the placebo check FAILED. TEST stays closed.**

| Detector | 2 false/day | 10 | 50 | 200 |
|---|---|---|---|---|
| Largest level | 0.013 | 0.058 | 0.346 | 0.567 |
| One-sided depth | 0.004 | 0.013 | 0.096 | 0.404 |
| Cancelled volume | 0.000 | 0.013 | 0.058 | 0.483 |
| Emptied side | 0.000 | 0.008 | 0.087 | 0.404 |
| Scan | 0.000 | 0.004 | 0.163 | 0.754 |
| XGBoost | 0.742 | 0.908 | 0.958 | 0.992 |
| SEQ | 0.908 | 0.942 | 0.967 | 0.983 |

The largest level reaches its upper end in 542 untouched seconds, so it cannot be set to 2 false episodes per day.
SEQ against XGBoost: +0.167, 95% interval +0.138 to +0.196.

| Planted size | Found | By chance | O1 | O2 | O3 |
|---|---|---|---|---|---|
| 0.02 | **0.087** | 0.000 | 0.138 | 0.125 | 0.000 |
| 0.2 | 0.138 | 0.000 | 0.200 | 0.212 | 0.000 |
| 0.5 | 0.625 | 0.000 | 0.787 | 0.550 | 0.537 |

The limit was chance + 0.05. The numbers of the TUNE table above therefore cannot be used as they are.
SEQ_U: shown 0.879, left out 0.338, mean 0.608. That is below SEQ (0.646), so SEQ stayed.
The diagnosis (2026-12-28) found the cause; see section 7. Repair round 1 was stopped without a result.

**Repair round 2 (2026-12-28, code bee7575, settings 8bc284113646, TUNE, 240 planted events; TEST closed): the placebo check passed.**

| Planted size | Found | By chance | O1 | O2 | O3 |
|---|---|---|---|---|---|
| 0.02 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.5 | 0.158 | 0.000 | 0.000 | 0.000 | 0.475 |

| Candidate | Shown | Left out | Mean |
|---|---|---|---|
| XGB | 0.446 | 0.037 | 0.242 |
| **SEQ (chosen)** | 0.642 | 0.079 | 0.360 |
| BOTH | 0.562 | 0.054 | 0.308 |
| BOTH_U | 0.475 | 0.079 | 0.277 |
| BOTH_US | 0.458 | 0.054 | 0.256 |
| BOTH_S | 0.404 | 0.004 | 0.204 |
| SEQ_U (section 5) | 0.517 | 0.083 | 0.300 |

| Pattern | SEQ | XGBoost | Unknown output | SEQ, pattern left out | Best rule | SEQ, version B |
|---|---|---|---|---|---|---|
| O1 spoofing | 0.588 | 0.463 | 0.138 | 0.075 | 0.013 | 0.425 |
| O2 layering | 0.625 | 0.212 | 0.125 | 0.062 | 0.013 | 0.487 |
| O3 liquidity pull | 0.713 | 0.662 | 0.200 | 0.100 | 0.013 | 0.812 |

- SEQ: 95% interval 0.55 to 0.73; +0.196 [+0.133, +0.254] against XGBoost. Small events are often missed (O1 0.148, O2 0.259, O3 0.333 in the lowest third of sizes).
- Version B: 0.575 against 0.642 for version A, inside the limit of H-O3. XGBoost finds as many of version B (0.575).
- H-O1, H-O2 and H-O3 would pass on TUNE. H-O2 passes only because the rules find almost nothing at this budget; the interval for O2 includes 0. **Left-out patterns are not really found.**

**Improvement round (section 8; finished 2026-12-28 on Kaggle, code c0d78ca, TUNE, 240 planted events; TEST closed)**

| Arm | Candidate | Shown | Left out | Mean | O1 / O2 / O3 left out | Version B |
|---|---|---|---|---|---|---|
| base | SEQ | 0.642 | 0.087 | 0.365 | 0.100 / 0.113 / 0.050 | 0.575 |
| big | SEQ | 0.754 | 0.100 | 0.427 | 0.037 / 0.175 / 0.087 | 0.721 |
| **mixed (kept)** | SEQ | 0.767 | **0.163** | **0.465** | 0.087 / 0.338 / 0.062 | 0.729 |

- **Rule:** `mixed` is 0.100 above `base` (needed 0.02) and its placebo check passed. It replaces round 2 and is the detector that goes to TEST.
- Most of the gain on shown patterns comes from the larger model (`big` +0.112). Mixing adds little there (+0.013) but lifts the left-out patterns (+0.063).
- **The gain on left-out patterns is almost only O2** (0.338). O1 (0.087) and O3 (0.062) are still not found when they were never shown. O1 and O2 are alike, so O2 is the mild case. "Finds unseen order-book patterns" may not be claimed from this, whatever the mean says.
- TUNE was used for every round, so expect lower numbers on TEST.

**Before TEST (written 2026-12-29, TEST closed):** TEST has 48 coin-days from August to November 2026 and is opened once with `colab/l2_open_test.py`. The cell stops if the kept arm is not `mixed`, if its placebo check is not stored as passed, or if the number of days is not 48. H-O1, H-O2 and H-O3 are decided there. Nothing is changed afterwards.

**TEST (opened 2026-12-29, code b327fc2, settings 1b0bc7785465):** SEQ, arm `mixed`, finds 0.840 [0.80, 0.88] of 576 planted events at 2 false episodes per coin-day; version B 0.776. H-O1, H-O2 and H-O3 passed. Left-out patterns: O1 0.188, O2 0.391, O3 0.057, so H-O2 passed only because the rules find nothing. Full table and limits: `results/L2_test.md`.

## Before the names can be shown (2026-12-29)
The detector says "one of the three", not which one. "Spoofing-like", "Layering-like" and "Liquidity-stress-like" (O3) therefore need, in this order:
1. A small step that tells the three apart, with "No clear match". Same method as protocol N1, trained on TRAIN, decided on TUNE. TEST has been opened, so its number for the names is a second use and is reported as such. Own protocol, written first.
2. The live order book: Binance's public depth stream with a snapshot, rebuilt with the code of `rebuild.py`, one row of features per second. To be compared with the stored days before it is trusted.
3. A second alert of its own in the database and the API, with the limit of TUNE. It is never mixed into the Integrity Score, which stays frozen.
The transformer only looks back, so a live service needs to wait for no later second.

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

## Result
Detectors not trained yet.

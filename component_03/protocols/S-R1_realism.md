# Protocol S-R1: are the synthetic events usable?
Written and frozen: 2026-12-25, before any realism result. Settings: `configs/synth.yaml`.

1. **Question.** Do injected pump events look like real pump events in the feature space the models see, and is the rest of the day untouched?
2. **Real events.** Sapienza list, Binance only, one row per symbol, date and hour. Three periods that never mix:
   | Period | Use |
   |---|---|
   | 2018-01 to 2019-06 | calibration of F1 (147 events with enough trades) |
   | 2019-07 to 2019-12 | this protocol |
   | 2020-01 onward | V2 only (S6); not downloaded or looked at before |
3. **Synthetic events.** F1 `medium` and `strong` from TRAIN days, versions A and B apart. `weak` is left out: it is set below the real range on purpose.
4. **Representation.** The frozen features, normalised by the coin's own past 7 days. For each event, the value furthest from 0 of every feature over the event's first 5 minutes. For altcoins the three large-trade tiers are the 95%, 99% and 99.7% quantiles of trade size over the 7 days before the event. Altcoins trade in only part of all minutes, so 10% valid minutes are enough for their scaling (50% for BTC and ETH). A real event starts at the first minute from 5 before to 30 after the announced time with more than 10 times the average volume of the 3 hours before; if there is none, at the announced minute.
5. **Discriminative score** (idea: RCGAN and RTSGAN evaluation). Random forest (300 trees, seed 0) and logistic regression, 5-fold cross-validation, out-of-fold AUC of real vs synthetic; 95% CI by bootstrap over events (2,000).
6. **Hypotheses**
   | ID | Statement | Pass |
   |---|---|---|
   | H-SR1 | real and synthetic pumps are hard to separate | random forest AUC <= 0.80, each version |
   | H-SR2 | synthetic pumps differ from normal minutes the way real ones do | rank correlation of the median feature profile, real vs synthetic, >= 0.6 |
   | H-SR3 | nothing outside the events changed | all minutes outside events and tails are identical to the original bars, 100% |
   The 0.80 limit is a DESIGN CHOICE. Reference points reported next to it: real calibration-period vs real realism-period pumps, and synthetic pumps vs random normal minutes.
7. **Repair rule.** At most 3 rounds, changing only F1 settings. Each round is logged below. If H-SR1 still fails, F1 stays, it is reported as failed, and conclusions on real pumps rest on V2.
8. **Known limits.** Real pumps are on small coins against BTC; injected ones are on BTCUSDT and ETHUSDT. F3 to F6 have no real anchor and are labelled assumption. F2 follows a published signature, not labelled events.

## Result, round 0 (Colab, 2026-12-25, config e520aba5)
| Hypothesis | Criterion | A | B | Verdict |
|---|---|---|---|---|
| H-SR1 random forest AUC, 52 real vs 54 synthetic | <= 0.80 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | **FAILED** |
| H-SR2 profile rank correlation | >= 0.6 | 0.823 | 0.846 | passed |
| H-SR3 minutes changed outside events | 0 | 0 of 305,863 (A and B together) | | passed |

References: real calibration-period (147) vs real realism-period (52) pumps 0.840 [0.771, 0.901]; synthetic vs normal minutes 0.996 (A), 1.000 (B).

### Diagnosis (8 TRAIN days, not a test)
1. **The comparison mixes two questions.** Normal minutes of the pumped altcoins against normal minutes of BTC/ETH, without any pump, already give AUC 0.998. H-SR1 as written therefore measures the coin type and cannot pass, whatever F1 looks like.
2. **F1 also has a real defect.** Real pumps jump within seconds on large trades; ours rose smoothly. Median z, real vs A: trade-level volatility 20 vs 2.6, largest 1-second move 20 vs 2.1, share of large trades 6.0 vs 0.7.
The realism-period feature medians were seen during this diagnosis. The repair below takes all its numbers from the calibration period only.

## Repair round 1 (written before its result)
- F1 version A replays the trade pattern of a random real calibration-period pump: arrival times, price path, side and size (as a z-score of log size), scaled to the level's price, trade-count and volume z.
- F1 version B is a parametric model (arrival decay, price jump and bounce, order length, size distribution) whose parameters are measured on the same calibration pumps.
- F2 to F6, the plan and the day selection do not change.
- **Added hypothesis H-SR1c (same-coin control):** F1 is injected into the same altcoin on the day before each realism-period event, at the same minute, with the replayed pump's own strength (version B: strength of a random calibration pump) and, instead of the 60-times cap, a cap at the 95% quantile of the real pumps' own multiples. Real vs these: random forest AUC <= 0.80, each version. Same features, windows, classifier, folds and bootstrap as H-SR1. Folds keep a real event and its own control together.
- H-SR1 is measured and reported again unchanged. It stays FAILED if it stays above 0.80.

### Result, round 1 (config bcdee193). Official: the Colab run of 2026-12-25
| Hypothesis | Criterion | A | B | Verdict |
|---|---|---|---|---|
| H-SR1 random forest AUC, 52 real vs 54 synthetic | <= 0.80 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | **FAILED** |
| H-SR1c same coin, 51 pairs | <= 0.80 | 0.813 [0.723, 0.892] | 0.820 [0.734, 0.898] | **FAILED**, both versions |
| H-SR2 profile rank correlation | >= 0.6 | 0.879 (round 0: 0.823) | 0.917 (round 0: 0.846) | passed |
| H-SR3 minutes changed outside events | 0 | 0 of 305,797 (A and B together) | | passed |

Logistic regression, same coin: A 0.642, B 0.734. References: real calibration-period (147) vs real realism-period (52) pumps 0.840 [0.771, 0.901];
synthetic vs normal minutes 0.997 (A), 1.000 (B).

**Two runs of H-SR1c.** A first run on the development machine gave A 0.823 [0.729, 0.902] and B 0.783 [0.685, 0.868], and B was first reported as passed.
That verdict is withdrawn.
- Cause: `StratifiedGroupKFold(shuffle=True, random_state=0)` cuts different folds in scikit-learn 1.10.0 (development) and 1.6.1. With 1.6.1 the development
  machine gives the four Colab numbers exactly. The synthetic trades are the same in both environments (equal checksums), and so is the forest on equal data.
- The Colab run is official: it was named as the source of the round 1 numbers, it covers all hypotheses in one run, and it is the less favourable one.
- Check after the result (not a new test): over 20 fold seeds the mean AUC is 0.827 to 0.828 for A and 0.812 to 0.816 for B. Both sit slightly above 0.80; the pass of B was a lucky fold cut.
- Check after the result: with 10 other random draws of the synthetic pumps (scikit-learn 1.10.0) A has a mean of 0.72 (0.61 to 0.79) and B 0.82 (0.73 to 0.85).
  One draw of 51 events is noisy. The verdict above is not changed by this.

**Decision: stop after round 1, train on version A as planned.** The gap that is left is no larger than the gap between real pumps of two periods (0.840).
The 51 events have been scored, so more tuning against them would fit this test set. Two rounds stay unused. F1 is one of six families, and
whether models trained on it find real pumps is measured directly: rehearsal in protocol M1 section 11, then V2 (S6).

## Changes after freeze
- 2026-12-25: H-SR1c added and F1 replaced after round 0, reasons above. Limit 0.80 unchanged.
- 2026-12-25: results store the library versions; the round 1 verdict for B is corrected from passed to FAILED (see the two runs above).

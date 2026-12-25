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

## Result
Not run yet.

## Changes after freeze
None.

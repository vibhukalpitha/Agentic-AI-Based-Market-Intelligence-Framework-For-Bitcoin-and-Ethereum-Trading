# Protocol M1: do the detectors find the synthetic events, and is that worth more than simple rules?
Written and frozen: 2026-12-25, before any model was trained. Settings: `configs/models.yaml`, `configs/features.yaml`.

1. **Data.** Training: TRAIN days only, injector version A. Selection and all numbers below: DEV. CAL and TEST are not loaded; the code refuses it.
2. **Input.** The last W normalised minutes of 22 features. W is one of 10, 15, 30: the one with the highest mean event recall of the three detectors (seed 0) at the primary budget on DEV, version A.
3. **Labels.** 1 = minute inside an event. 0 = other minutes of the injected days and clean TRAIN minutes, stress hours included (the score is not meant to be a volatility alarm). Minutes after an event that still hold its tail or lie within W minutes of it are left out of training.
4. **Detectors** (3 seeds each): autoencoder (normal minutes only, no stress hours), XGBoost, transformer encoder.
   **Baselines:** largest absolute z of the last minute, Isolation Forest (Liu et al. 2008), one-line rule = z of log volume (Wu and Keogh warning). "Best single detector" is compared in S4 with the stacker.
5. **Metric.** Threshold: at most B false episodes per symbol-day on the clean DEV days (alert minutes at most 5 apart are one episode). Event recall = share of injected DEV events with an alert between start and end + 2 minutes. Primary B = 2; also 1 and 4. Secondary: delay, PR-AUC over minutes. No point adjustment. Range-based and VUS metrics follow in S4 on the fused score.
6. **Statistics.** Recall averaged over seeds; 95% CI and paired differences by bootstrap over injected days (2,000).
7. **Hypotheses (on DEV)**
   | ID | Statement | Pass |
   |---|---|---|
   | H-M1 | XGBoost and the transformer each beat the best baseline (version A) | lower CI end of the recall difference > 0, each model |
   | H-M2 | they do not depend on the injector | recall on version B >= recall on version A - 0.10, each model |
   | H-M3 | they find families never seen in training | leave-one-family-out recall on the left-out family above the best baseline on that family, in at least 4 of 6 families, each model |
   | H-M4 | there is enough training data | recall with all TRAIN events - recall with half of the days < 0.03, mean of the two models |
   | H-M5 | the autoencoder adds something | recall above Isolation Forest (point estimate) |
   "Best baseline" is the baseline with the highest recall in the same comparison.
8. **Repair rule.** At most 3 rounds, on DEV only, each logged below. If H-M4 fails, more injected TRAIN days are added as a separate extension with its own seed (DEV, CAL and TEST days stay as they are); that counts as one round.
9. **Out-of-fold scores for S4.** Injected and clean days of TRAIN+DEV in 5 time blocks; each block is scored by models trained on the other blocks, 1 day of embargo on both sides.
10. **Known limits.** Thresholds and recall both come from DEV, so these numbers choose and compare models; the claim is tested in S4 on TEST. Events per family are few (about 27 on DEV per version). F3 to F6 sizes are assumptions.
11. **Rehearsal of V2 on real pumps** (added 2026-12-25, before any training and before any model or baseline was run on these events).
    - Events: the 52 real Binance pumps of July to December 2019. Not used to calibrate F1. They were the real side of S-R1, so they are not untouched data. The pumps from 2020 onward stay closed until S6.
    - Models: the main models of section 4, not retrained (trained on BTC/ETH and synthetic events only). Same features, each coin scaled by its own past 7 days (10% valid minutes are enough, as in S-R1).
    - Altcoins have no trade in about half of all minutes. Only minutes with trades are scored; earlier empty minutes inside the window count as usual (z = 0). Checked on calibration-period pumps: without this rule the median coin has a complete 10-minute window in only 2% of its minutes.
    - Threshold: one per detector, at most 2 false episodes per coin-day over the 3 days before the events, all coins together.
    - Found = an alert from 5 minutes before to 15 minutes after the announced time. Chance = the same window at the same time on the 3 earlier days. 95% CI by bootstrap over coins.
    - **H-M6** (each of XGBoost and transformer): recall minus chance has a lower CI end > 0, and recall is above the price-only rule (absolute z of the one-minute return). These are the V2 criteria of the plan. All baselines of section 4 are reported beside it.
    - If H-M6 fails, a repair may use this period as DEV data and counts as one of the 3 rounds of section 8.

## Result
Not run yet.

## Changes after freeze
None.

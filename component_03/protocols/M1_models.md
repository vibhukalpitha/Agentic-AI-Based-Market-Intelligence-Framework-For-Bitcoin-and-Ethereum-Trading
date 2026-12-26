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

### Round 0 (Colab T4, 2026-12-25, settings f1c5519cfca0; scikit-learn 1.6.1, torch 2.14.1, xgboost 3.4.1)
Window 15 minutes. 160 injected DEV events per version, 528 clean symbol-days.
| Detector | Recall A at 2 false episodes per day (95% CI) | Recall B |
|---|---|---|
| XGBoost | 0.627 [0.544, 0.712] | 0.581 |
| Transformer | 0.496 [0.419, 0.575] | 0.365 |
| Autoencoder | 0.367 [0.306, 0.427] | 0.371 |
| largest absolute z (best baseline) | 0.294 [0.244, 0.338] | 0.194 |
| Isolation Forest | 0.285 [0.240, 0.329] | 0.208 |
| volume rule | 0.087 [0.044, 0.138] | 0.069 |

| ID | XGBoost | Transformer |
|---|---|---|
| H-M1 | +0.333 [+0.252, +0.410], passed | +0.202 [+0.110, +0.285], passed |
| H-M2 | A - B = +0.046, passed | A - B = +0.131, **FAILED** |
| H-M3 | 2 of 6 families, **FAILED** | 0 of 6 families, **FAILED** |
| H-M4 | gain from half to all days 0.056 (mean of both), **FAILED** | |
| H-M5 | autoencoder 0.367 against 0.285, passed | |

Reading:
- H-M3: the supervised models know what they were shown. With F1 left out XGBoost finds 0.00 of the pumps, while the autoencoder (never shown any event) and the largest z find 0.92.
  The claim "the supervised detectors find unknown families" is dropped. Whether the fused score does, with the autoencoder in it, is a new question for the S4 protocol.
- H-M2: the transformer partly learned the habits of injector A.
- H-M4: more TRAIN days are likely to help. Section 8 already says what follows: extra TRAIN days with their own seed.
- F3 (rush bursts) and F6 (slow drift) stay hard for every detector (recall at most 0.21).

The run stopped after this result with a software error (a text type some pandas versions refuse), before the rehearsal of section 11. Fixed; no setting changed.

## Changes after freeze
- 2026-12-25, after round 0: the out-of-fold scores of section 9 are made once, after the last repair round, by a separate command (`models oof`). They are input for S4 and decide nothing here.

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
A second run the next day reused the saved models, gave the same numbers and added the rehearsal:

**Rehearsal on 52 real pumps, July to December 2019 (32 coins)**
| Detector | Recall (95% CI) | Chance | Minus price-only rule |
|---|---|---|---|
| Autoencoder | 0.962 [0.898, 1.000] | 0.056 | -0.019 |
| XGBoost | 0.654 [0.549, 0.769] | 0.030 | -0.327 |
| Transformer | 0.596 [0.500, 0.673] | 0.026 | -0.385 |
| largest absolute z | 1.000 [1.000, 1.000] | 0.032 | +0.019 |
| volume rule | 0.962 [0.909, 1.000] | 0.038 | -0.019 |
| Isolation Forest | 1.000 [1.000, 1.000] | 0.032 | +0.019 |
| price only | 0.981 [0.932, 1.000] | 0.032 | |

H-M6 **FAILED** for both supervised models: far above chance, but below the price-only rule.
These pumps are large price jumps on small coins, so simple rules find nearly all of them. On the six synthetic families the same rules stay below 0.30.

### Diagnosis (2026-12-26; not a test)
Small models on 8 BTC/ETH TRAIN days with 64 sets of synthetic events, F1 built from pumps before 2018-10-24, checked on the 73 calibration-period pumps after that date.
Neither the 52 rehearsal pumps nor the 2020+ pumps were used. XGBoost only, two seeds each; synthetic recall is measured on two held-out days.
| Training | Synthetic recall | Real pumps found |
|---|---|---|
| calm normal days only | 0.73 | 0.92 |
| + normal minutes of the May 2022 and November 2022 crash weeks | 0.82 | 0.71 |
| the same without their most volatile 22% of hours | 0.80 | 0.89 |
| 3 instead of 8 event sets per day, crash weeks included | 0.79 | 0.80 |
| 3 event sets per day, and events also placed on crash days | 0.76 | 0.63 |
1. **Supposed cause (not confirmed by round 1, see there).** Crash hours are "normal" examples, so the model learns that a violent price move alone is not suspicious. Real pumps are violent price moves.
   This was a deliberate choice (section 3: the score should not be a volatility alarm); its price was not known before the rehearsal.
2. More synthetic events alone raise synthetic recall but did not help on real pumps in this small check (also not confirmed by round 1).
3. Second, smaller cause: thinly traded coins give higher scores on normal minutes, which raises their common threshold. A threshold per coin found 0.02 to 0.05 more.
   This belongs to the scoring stage and to the V2 protocol, not to this repair.

## Repair round 1 (written 2026-12-26, before its training; settings in `configs/extension.yaml` and `configs/models.yaml`)
1. **More TRAIN days** (section 8, because H-M4 failed): 120 extra symbol-days with 960 events, version A, own seed, no date of the first plan. DEV, CAL and TEST days do not change.
2. **Two arms**, equal in everything else: `with_stress` (as before) and `without_stress` (the 1% most volatile hours of TRAIN are not used as normal examples of XGBoost and
   the transformer; the autoencoder never used them). These hours stay in the clean DEV days, so false alarms in volatile hours still count against the budget.
3. **Choice between the arms:** the higher mean of four numbers: DEV event recall (version A) and recall on the 52 rehearsal pumps, each for XGBoost and transformer, 3 seeds.
   Synthetic and real events weigh the same (DESIGN CHOICE). The diagnosis suggests `without_stress` will win. From here on the 52 pumps are development data.
4. Window stays 15. Then all hypotheses H-M1 to H-M6 are measured again on the chosen arm with unchanged limits. Round 0 stays in this file as it is.
5. If H-M6 fails again, it is reported as failed. The fused score, which also contains the autoencoder, gets its own hypothesis on these pumps in the S4 protocol. The claim about real manipulation rests on V2 (2020 onward, S6).

### Result of repair round 1 (Colab T4, 2026-12-26, settings 45e5d27863f2, same library versions as round 0)
| Arm | DEV recall A, XGBoost / transformer | Real 2019 pumps, XGBoost / transformer | Mean |
|---|---|---|---|
| with_stress (**chosen**) | 0.710 / 0.688 | 0.840 / 0.519 | 0.689 |
| without_stress | 0.733 / 0.704 | 0.840 / 0.365 | 0.660 |

Chosen arm, 160 injected DEV events per version, 528 clean symbol-days, 52 real pumps:
| Detector | Recall A (95% CI) | Recall B | Real 2019 pumps (95% CI) |
|---|---|---|---|
| XGBoost | 0.710 [0.625, 0.788] | 0.679 | 0.840 [0.741, 0.917] |
| Transformer | 0.688 [0.615, 0.760] | 0.519 | 0.519 [0.418, 0.614] |
| Autoencoder | 0.362 [0.304, 0.421] | 0.358 | 0.962 [0.898, 1.000] |
| largest absolute z (best baseline) | 0.294 [0.244, 0.338] | 0.194 | 1.000 |
| Isolation Forest | 0.285 [0.237, 0.331] | 0.221 | 1.000 |
| volume rule | 0.087 [0.044, 0.138] | 0.069 | 0.962 [0.909, 1.000] |
| price only | not measured | not measured | 0.981 [0.932, 1.000] |

| ID | XGBoost | Transformer |
|---|---|---|
| H-M1 | +0.417 [+0.344, +0.490], passed | +0.394 [+0.304, +0.479], passed |
| H-M2 | A - B = +0.031, passed | A - B = +0.169, **FAILED** |
| H-M3 | 2 of 6 families, **FAILED** | 0 of 6 families, **FAILED** |
| H-M4 | gain from half to all days 0.040 (mean of both), **FAILED**; XGBoost -0.019, transformer +0.100 | |
| H-M5 | autoencoder 0.362 against 0.285, passed | |
| H-M6 | -0.141 against price only, **FAILED** | -0.462 against price only, **FAILED** |

Reading:
- **The diagnosis above is not confirmed.** Leaving out the most volatile hours changed nothing for XGBoost on real pumps (0.840 in both arms) and the transformer got worse (0.365 against 0.519).
  The small check used XGBoost only, 8 days and two crash weeks; it did not carry over to the full training. Why the transformer misses real pumps is not known.
- The extra days are the only change shared by both arms. With them XGBoost rose from 0.654 to 0.840 on real pumps and from 0.627 to 0.710 on DEV, the opposite of point 2 of the diagnosis.
- The two arms differ by 0.029 on a rule that rests on 52 pumps. The choice follows the rule written before; it is not evidence that volatile hours help.
- XGBoost no longer gains from more days. The transformer still does, and it still depends on the injector.

**Decision at that time: S3 ends here; two rounds stay unused.** (Reopened the same day for round 2, see below.) The open failures (H-M3, H-M6) have one thing in common: a model trained on examples misses what it was not shown, while the detectors
that only know normal data often find it (pumps and wash, not drift). That is a question of fusion (S4), and further rounds against the same 52 pumps would fit them.

## Repair round 2 (written 2026-12-26, before its training)
**Why reopened.** The author asked for a different way, not more tuning. A short literature review (`docs/RELATED_WORK.md`) shows that published pump detectors are trained on real pumps, not on synthetic ones.
Our models had never seen a real pump, nor a normal minute of a small coin.

**Check before writing this** (8 BTC/ETH TRAIN days, two seeds; trained on real pumps before 2018-10-24, measured on the 73 calibration-period pumps after it; the 52 rehearsal pumps and the 2020+ pumps were not used):
| Training | Synthetic recall, XGBoost / transformer | Later real pumps, XGBoost / transformer |
|---|---|---|
| synthetic events only | 0.82 / 0.88 | 0.71 / 0.39 |
| + normal minutes of the small coins | 0.82 / 0.90 | 0.22 / 0.23 |
| + those and the earlier real pumps | 0.82 / 0.88 | 0.99 / 0.99 |
| same, only the 36 later pumps on coins never seen in training | | 1.00 / 0.99 |
| XGBoost with autoencoder error and largest z as extra inputs (XGBOD), no real pumps | 0.82 / not run | 0.21 / not run |
The failure of the transformer appears in this check too (0.39), which it did not in the check before round 1 (that one had no transformer). Whether the gain holds in the full training is what this round measures.

1. **One change:** the 147 real Binance pumps of January 2018 to June 2019 join the training of XGBoost and the transformer as events of family F1 (first 5 minutes from the measured start; one real pump weighs as much as one synthetic event),
   with up to 600 normal minutes per event from the same coin on the 3 days before. Everything else is as in round 1, arm `with_stress`. The autoencoder still learns from normal BTC/ETH minutes only.
2. When F1 is left out (H-M3), the real pumps are left out too.
3. **What this changes in the claims.** F1 was already calibrated on these 147 pumps; now the models see them directly. The statement "trained on synthetic events only, works on real ones" is no longer made for these models.
   For that question the round 1 models stay the evidence (real pumps of 2019: XGBoost 0.840, transformer 0.519), and they will also be scored in V2. For round 2, late 2019 and V2 test later pumps, not a new kind of event.
4. **Keep or reject:** the mean of the four numbers of round 1 (DEV recall A and recall on the 52 pumps, XGBoost and transformer) must be at least the 0.689 of round 1; otherwise the round 1 models are used.
5. All hypotheses are measured again with unchanged limits. Of the 52 rehearsal pumps, 18 are on coins without a pump in training; their recall is reported apart.
   H-M6 asks for recall above the price-only rule, which is at 0.981: it can only pass if practically all 52 are found. The limit is not changed.
6. S3 ends after this round whatever the result; the third round stays unused. The out-of-fold scores are therefore made in the same run.

### Result of repair round 2 (Colab T4, 2026-12-26, settings 1b4eb9d71134, same library versions)
| Detector | Recall A (95% CI) | Recall B | Real 2019 pumps (95% CI) | on the 18 on new coins | Chance |
|---|---|---|---|---|---|
| XGBoost | 0.740 [0.662, 0.817] | 0.656 | 1.000 | 1.000 | 0.041 |
| Transformer | 0.579 [0.508, 0.648] | 0.456 | 1.000 | 1.000 | 0.026 |
| Autoencoder | 0.362 [0.304, 0.421] | 0.358 | 0.962 [0.898, 1.000] | 0.889 | 0.049 |
| largest absolute z (best baseline on DEV) | 0.294 [0.244, 0.338] | 0.194 | 1.000 | 1.000 | 0.032 |
| Isolation Forest | 0.285 [0.237, 0.331] | 0.221 | 1.000 | 1.000 | 0.032 |
| volume rule | 0.087 [0.044, 0.138] | 0.069 | 0.962 [0.909, 1.000] | 1.000 | 0.038 |
| price only | not measured | not measured | 0.981 [0.932, 1.000] | 0.944 | 0.032 |

| By family (A) | F1 | F2 | F3 | F4 | F5 | F6 |
|---|---|---|---|---|---|---|
| XGBoost, seen | 0.99 | 1.00 | 0.41 | 0.93 | 0.63 | 0.49 |
| Transformer, seen | 0.60 | 0.94 | 0.64 | 0.68 | 0.29 | 0.31 |
| Autoencoder | 0.90 | 0.86 | 0.18 | 0.20 | 0.00 | 0.04 |
| XGBoost, unseen | 0.08 | 0.59 | 0.00 | 0.26 | 0.04 | 0.07 |
| Transformer, unseen | 0.00 | 0.00 | 0.00 | 0.04 | 0.00 | 0.00 |
| best simple rule | 0.92 | 0.04 | 0.00 | 0.81 | 0.08 | 0.04 |

| ID | XGBoost | Transformer |
|---|---|---|
| H-M1 | +0.446 [+0.375, +0.517], passed | +0.285 [+0.192, +0.377], passed |
| H-M2 | A - B = +0.083, passed | A - B = +0.123, **FAILED** |
| H-M3 | 2 of 6 families, **FAILED** | 0 of 6 families, **FAILED** |
| H-M4 | gain from half to all days -0.037 (mean of both), passed | |
| H-M5 | autoencoder 0.362 against 0.285, passed | |
| H-M6 | +0.019 against price only, passed | +0.019 against price only, passed |

Keep rule (point 4): (0.740 + 0.579 + 1.000 + 1.000) / 4 = 0.830, at least 0.689: **the round 2 models are used.**

Reading:
- Both models now find all 52 pumps of late 2019, also the 18 on coins never seen in training. This is development data.
- H-M6 passes by one pump. The largest z and Isolation Forest also find all 52, so this does not show that the models beat simple rules on pumps; it shows that they no longer lose them.
- **The price:** the transformer lost synthetic recall (0.688 to 0.579; F1 0.86 to 0.60), and its learning curve is no longer rising in order (0.600, 0.669, 0.579). One explanation is that
  real pumps of small coins and synthetic events on BTC/ETH pull it apart; this was not tested. H-M4 passes partly because of this drop, not because more data was shown to be useless.
- H-M3 fails for the third time: trained models do not find families they were not shown. S4 tests whether the fused score does (H-S4).

**S3 is closed.** The third round stays unused.

## Changes after freeze
- 2026-12-25, after round 0: the out-of-fold scores of section 9 are made once, after the last repair round, by a separate command (`models oof`). They are input for S4 and decide nothing here.
- 2026-12-26: repair round 1 (first of at most 3), described above.
- 2026-12-26: repair round 2 (second of at most 3), described above. The rehearsal table also shows the recall on coins without a pump in training.

# Protocol M2: kinds of manipulation nobody showed the models
Written: 2026-12-26, before any full training of this design. S3 was closed; it is opened again for this purpose only, by decision of the author:
finding unseen kinds is a main part of the research, and a transformer stays in the system because the data is a time series.

1. **What failed before.** Models trained on labelled families do not find a family they were not shown (H-M3, three times) and the S4 baseline neither (H-S4: 1 of 6). Two causes:
   - The transformer learned the shapes of the six families, never what a normal course of the market looks like.
   - The fused average lost the detector that did see the event: on unseen F1 the autoencoder finds 0.92 and the average 0.12.
     This second point was seen on DEV, so DEV is no longer neutral for the fusion rule. The confirmation is H-S8 on TEST.
2. **New detector: one transformer with two jobs** (`src/c03/models/sequence.py`), 96 minutes of context, looks back only, one label per minute.
   - `known`: labelled events of version A on TRAIN days, and the 147 real pumps before July 2019 with normal days of the same coins.
   - `unknown`: normal TRAIN minutes of BTC and ETH against random disturbances of them (`src/c03/models/disturb.py`): minutes pasted from another day, a shift, a stretch or a freeze of a random set of features,
     1 to 45 minutes long. They do not copy a family. They were fixed as a list before the first check and not changed after seeing results by family.
   - Published ideas: Time-RCD (ICML 2026), CutAddPaste (KDD 2024), COUTA, and separate outputs for shown and pseudo anomalies (Ding et al., CVPR 2022). See `docs/RELATED_WORK.md`.
     Sizes, lengths and the 96 minutes are DESIGN CHOICES. Settings: `configs/unseen.yaml`.
   - The models of M1 are not changed and not trained again. The transformer of M1 stays as a comparison.
3. **Leave one family out.** For every family the transformer is trained again (seed 0) without any stretch that touches that family or its after-effect; for F1 also without the small coins. XGBoost and the M1 transformer without the family come from M1.
   The generic disturbances stay. The autoencoder never sees any family.
4. **Choice of the fused score on DEV:** the highest mean of three numbers at 2 false episodes per symbol-day: recall on families that were shown (version A), recall on unseen families (mean over the six), recall on the 52 real pumps of 2019.
   Within 0.01 the simpler one wins.
   | Name (simplest first) | Channels |
   |---|---|
   | MEAN3 | mean of autoencoder, XGBoost, M1 transformer (the baseline) |
   | SEQ4 | mean of autoencoder, XGBoost, `known`, `unknown` |
   | SEQ5 | SEQ4 with the M1 transformer |
   | TWO | two channels, XGBoost + `known` and autoencoder + `unknown`; the larger rank counts, both share one budget |
   Fitted weights (LR3, LR4) are not used again: they would need out-of-fold scores of the new models and were not better by more than 0.01.
   If MEAN3 wins, the new design is reported as not better.
5. **Always reported beside it:** the table with and without the transformer, XGBoost trained on the same disturbances (`xgboost_disturbed`: is the transformer worth it?), all simple rules.
6. **Hypotheses.** H-S1 to H-S7 of protocol S4 stay with unchanged limits and are measured with the new score. H-S4 keeps its failed result of round 0 beside the new one. New:
   | ID | Data | Statement | Pass |
   |---|---|---|---|
   | H-S8 | TEST, once, together with H-S1 to H-S7 | the fused score finds families no trained model was shown | above the best simple rule in at least 4 of 6 |
7. This is the only round. Whatever comes out on DEV is frozen, then TEST is opened once.

## Small check before writing this
TRAIN days only, BTC and ETH. Training: 139 clean symbol-days, 944 events. Test: 624 events and 26 clean symbol-days between 29 August and 10 September 2023, one model each. The test days were looked at several times to choose the design, so these numbers are optimistic.

| Recall at 2 false episodes per day | F1 | F2 | F3 | F4 | F5 | F6 | mean |
|---|---|---|---|---|---|---|---|
| best simple rule (any of four) | 0.67 | 0.06 | 0.04 | 0.59 | 0.16 | 0.04 | |
| XGBoost, family unseen | 0.09 | 0.53 | 0.00 | 0.49 | 0.36 | 0.37 | 0.31 |
| disturbances only, transformer (no family ever shown) | 0.76 | 0.76 | 0.59 | 0.62 | 0.36 | 0.13 | 0.54 |
| disturbances only, XGBoost (no family ever shown) | 0.73 | 0.94 | 0.20 | 0.67 | 0.25 | 0.12 | 0.49 |
| **SEQ4, family unseen** | 0.96 | 0.93 | 0.26 | 0.94 | 0.75 | 0.41 | **0.71** |
| TWO, family unseen | 0.94 | 0.85 | 0.35 | 0.94 | 0.76 | 0.42 | 0.71 |
| SEQ4, all families shown | 1.00 | 1.00 | 0.87 | 0.99 | 1.00 | 0.89 | 0.96 |
| XGBoost, all families shown | 0.93 | 1.00 | 0.72 | 0.90 | 0.99 | 0.87 | 0.90 |

- Part of the gain on an unseen family can come from related families that were shown (a sweep and a pump both move price and volume). The rows "no family ever shown" are free of this.
- The F2 model of this check also had a third job (predicting the next minute), dropped later.
- Tried and dropped: predicting the next minute as the anomaly score (0.00 to 0.41 per family), time of day as input (F5 0.19 against 0.30 to 0.36 without), longer disturbances (worse on five of six families).
- Real pumps: trained without small coins, the transformer found only 0.12 (`unknown`) and 0.03 (`known`) of 73 later pumps; adding only normal days of small coins to the `unknown` job made it worse (0.01).
  With the earlier real pumps and their coins' normal days in the `known` job: 1.00 (`known`), 0.30 (`unknown`). So on small coins the pump evidence comes from the known job, not from the unseen one.
- The final code of this repository, trained once on the same small data with all families shown, gave the same picture: `known` 0.96 and 1.00 on later real pumps, `unknown` 0.86 and 0.23 (one model).
- The full training uses more steps and larger batches than this check (3,000 against 1,500; about four times the batch). That size was not checked.

## Result
Training finished 2026-12-26 11:38 UTC on a T4 (12 detectors). The first `python -m c03 score dev` was stopped by a power cut before it printed or stored any result; it ran again with the same models and settings on a CPU (code 0752c03, settings 39dd01110150, finished 17:22 UTC).

**SEQ4 chosen** (autoencoder, XGBoost and both outputs of the new transformer). TEST not opened. Full table: `results/S4_round1.md`.
| Candidate | Shown | Unseen | Real 2019 pumps | Mean |
|---|---|---|---|---|
| MEAN3 (S4 baseline) | 0.700 | 0.161 | 1.000 | 0.620 |
| **SEQ4** | 0.863 | 0.372 | 1.000 | 0.745 |
| SEQ5 | 0.838 | 0.303 | 1.000 | 0.714 |
| TWO | 0.812 | 0.330 | 0.981 | 0.708 |

- H-S4 passed, but narrowly: above the best simple rule in **4 of 6** unseen families. The printed "5 of 6" counted a tie on F5 (2 of 26 events each) as above, because one side was rounded; the code is corrected.
  F3 (0.04 against 0.00) and F6 (0.07 against 0.04) are above by one event each. Unseen pump and dump falls below the simple rule (0.23 against 0.92). Clear gains: wash (0.96 against 0.04).
- H-S5 passed. Alone, `sequence_known` finds more shown events than the fused score (0.900 against 0.863); `sequence_unknown` finds 0.250.
- The small check above (unseen 0.71) was far too optimistic. Protocol M4 looks into why.

## Changes after freeze
- 2026-12-26, before any result was seen: faster scoring code and resuming (`scoring/saved.py`, `Net.newest`). No setting, model or rule changed.

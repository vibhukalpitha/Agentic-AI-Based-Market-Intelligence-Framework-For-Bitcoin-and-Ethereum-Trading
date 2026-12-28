# Protocol S4: the fused score and the Integrity Score
Written and frozen: 2026-12-26, after S3 and before any fused score was computed on DEV, CAL, TEST or the real pumps.
(A few fusion rules were tried on 2026-12-26 with small XGBoost models on 8 TRAIN days and calibration-period pumps, see the diagnosis in M1. They showed that averages can find real pumps that XGBoost misses; no weights are taken from there.)

1. **Inputs.** Detector scores averaged over 3 seeds. Each is turned into a rank among normal TRAIN minutes: `r = -log10(share of normal minutes with a score at least as high)` (idea: Kriegel et al. 2011).
2. **Four candidates for the fused score**
   | Name | Definition |
   |---|---|
   | LR3 | logistic regression on r of autoencoder, XGBoost, transformer (the plan; Wolpert 1992) |
   | LR4 | the same with r of the largest absolute z as a fourth input |
   | MEAN | plain mean of the four r, nothing fitted |
   | MEAN3 | plain mean of r of autoencoder, XGBoost, transformer (added 2026-12-26) |
   Logistic regressions are fitted on the out-of-fold scores of TRAIN days only, with non-negative weights (more suspicion of one detector can never lower the total) and every event weighing the same.
3. **Choice on DEV:** the highest mean of two numbers, event recall on injected DEV days (version A) and recall on the 52 real pumps of 2019, both at 2 false episodes per day. Within 0.01 the simpler one wins (MEAN3, MEAN, LR3, LR4).
   The winner is fitted once more on TRAIN and DEV out-of-fold scores and then frozen.
4. **Integrity Score.** `p` = conformal p-value of the fused score against the scores of the same coin in the past 7 days (Bates et al. 2023), only past minutes. Minutes in ALERT stay in the reference.
   Shown score: linear in log10(p) between fixed points: p = 1 gives 100, the WATCH level gives 70, the ALERT level gives 40, the smallest possible p gives 0.
   WATCH and ALERT start at 0.01 and 0.003. They are moved once, on clean CAL days, so that ALERT gives at most 2 episodes per symbol-day (WATCH stays at the same ratio), then frozen.
   Adaptive conformal inference (Gibbs and Candes 2021) is compared with fixed levels on CAL and used only if it brings the monthly ALERT rate closer to the level.
5. **Comparisons, always beside the fused score:** each single detector, largest absolute z, price only (absolute z of the one-minute return), Isolation Forest, volume rule. All at the same number of false episodes.
6. **Hypotheses**
   | ID | Data | Statement | Pass |
   |---|---|---|---|
   | H-S1 | TEST, once | the fused score beats the best simple rule (largest z, price only, Isolation Forest, volume rule) | lower CI end of the recall difference > 0, version A |
   | H-S2 | TEST, once | the fused score is at least as good as XGBoost, the best single detector on DEV | lower CI end of the recall difference > -0.05, version A |
   | H-S3 | TEST, once | it does not depend on the injector | recall B >= recall A - 0.10 |
   | H-S4 | DEV | it finds families no trained model was shown (detectors and fusion both without the family) | above the best simple rule on that family in at least 4 of 6 |
   | H-S5 | 52 real pumps of 2019 (development data) | it does not lose the real pumps | recall minus chance: lower CI end > 0, and recall >= price only - 0.05 |
   | H-S6 (V0) | clean TEST days | the alert burden is what is claimed | share of ALERT minutes within 0.7 to 1.3 times the level |
   | H-S7 (V4) | clean TEST days | no silent drift | the same band in at least 80% of the symbol-months |
   95% CI by bootstrap over days (2,000), for pumps over coins.
7. **V2 (S6, pumps from 2020 onward, still closed).** The plan asks for recall above the price-only rule. On the 2019 pumps that rule already finds 0.981, so almost nothing can be clearly above it.
   Both will be reported in S6: the original criterion, and "not more than 0.05 below price only". If only the second holds, the text says "as good as a price rule on pumps", not "better".
   The gain claimed for the fused score is on patterns the price rule cannot see (H-S1, H-S4).
8. **TEST is opened once**, by one command, after steps 1 to 4 are frozen and H-S4 and H-S5 are written down. Failed hypotheses are reported as failed.

## Result
### Round 0, the baseline (Colab T4, 2026-12-26, settings 001449aae492; DEV and CAL, TEST not opened)
| Candidate | DEV recall A | Real 2019 pumps | Mean |
|---|---|---|---|
| MEAN2 | 0.662 | 1.000 | 0.831 |
| MEAN3 (**chosen**: within 0.01 of the best, simpler) | 0.700 | 1.000 | 0.850 |
| MEAN | 0.650 | 1.000 | 0.825 |
| LR3 | 0.713 | 1.000 | 0.856 |
| LR4 | 0.719 | 1.000 | 0.859 |

Fused score: recall A 0.700 [0.625, 0.775], B 0.625. XGBoost alone: 0.725 [0.644, 0.812], B 0.669. The average is not better than XGBoost on families that were shown.

| Family | Fused, unseen | Fused, seen | Best simple rule |
|---|---|---|---|
| F1 pump and dump | 0.12 | 0.96 | 0.92 |
| F2 wash | 0.59 | 1.00 | 0.04 |
| F3 rush burst | 0.00 | 0.63 | 0.00 |
| F4 sweep | 0.26 | 0.89 | 0.81 |
| F5 contextual | 0.00 | 0.46 | 0.08 |
| F6 drift | 0.00 | 0.26 | 0.04 |

- **H-S4 FAILED** (above the best simple rule in 1 of 6 families). H-S5 passed (1.000 against 0.981; minus chance [+0.920, +0.983]).
- Levels on CAL: ALERT p <= 0.0019, WATCH p <= 0.0063, adaptive level (monthly distance 0.072 against 0.112). 1.98 episodes per symbol-day.
- DEV events that reach ALERT: 0.594 (A), 0.525 (B); WATCH or ALERT: 0.825, 0.719. SPOT flags about as many minutes (0.0017 against 0.0019), but only 48% of the flagged minutes are the same.
- The author decided to solve the unseen families and to keep a transformer: protocol `M2_unseen.md`. This round stays as the baseline.

## Changes after freeze
Both made on 2026-12-26, before any fused score was measured on DEV, CAL, TEST, the 52 pumps or V2:
- Candidate MEAN3 added. In the small check of M1 round 2 it was as good as MEAN and it is simpler.
  Two-layer rules (alert when either a price rule or the models are extreme, sharing one budget) were tried in the same check and rejected: they did not beat the plain means.
- The detectors come from M1 round 2 (or round 1, by the rule written there). Round 2 models have seen real pumps of 2018 to mid 2019, so H-S5 and V2 test later pumps. The round 1 models are scored beside them in V2 as the synthetic-only reference.

Added on 2026-12-26 after the result of M1 round 2 was known, still before any fused score was measured (made concrete in `configs/scoring.yaml` and `src/c03/scoring/`):
- **Candidate MEAN2**, the plain mean of r of autoencoder and XGBoost. Reason: the transformer lost DEV recall in round 2 (0.688 to 0.579). The rule must be able to leave it out.
  Order of simplicity: MEAN2, MEAN3, MEAN, LR3, LR4.
- Rank reference: 400,000 usable normal TRAIN minutes, one fixed random sample for all detectors. Above the largest normal score r keeps rising by at most 1. Out-of-fold scores are ranked among the normal minutes of their own fold, because each fold has its own models.
- Fit of the logistic regressions: minutes in the tail of an event are left out; all events together have the weight share used in M1 (0.2).
- Conformal p-value: NO_DATA until half of the past week is known. Alerts at most 5 minutes apart are one episode, as in M1.
- H-S4: XGBoost and transformer trained without the family (seed 0, from M1) with the autoencoder; if the winner is a logistic regression, it is fitted again without the family.
- Levels on CAL: the largest level, in steps of 0.0001, before the budget of 2 episodes is first exceeded. "Closer to the level" for ACI means the smaller mean |log(monthly ALERT share / level)| over the symbol-months. ACI step: 5% of the level (DESIGN CHOICE). ACI is used only if it also stays within the budget of 2 episodes.
  ACI steers the ALERT share towards the level by construction, so with ACI H-S6 and H-S7 are easy to pass. TEST therefore also reports both numbers for the same level without adaptation.
- Cross-check: a peaks-over-threshold limit fitted on DEV (the core of SPOT, Siffer et al. 2017) is compared with our ALERT minutes on CAL. It decides nothing.
- Burden and thresholds on TEST use all real TEST minutes without synthetic events. The share of events that reach ALERT is reported beside the recall at equal false episodes.
- H-S1 to H-S3 compare detectors at a threshold set on the clean TEST days themselves, equally for all of them, as M1 did on DEV. The share that reaches ALERT uses only the levels frozen on CAL.

## Illustration: known events on BTC and ETH (days chosen 2026-12-26, before any fused score was computed)
Asked for by the author. It runs after the score is frozen, changes nothing and passes or fails nothing. These are known market events, **not proven manipulation** of BTC or ETH. Only the case of 2024-01-09 is documented by a court; one case gives no recall number.
| Day (UTC) | Event | Split |
|---|---|---|
| 2022-05-11 | collapse of Terra/LUNA | TRAIN |
| 2022-11-08 | FTX: withdrawals stop, Binance announces a takeover | TRAIN |
| 2023-03-11 | USDC loses its peg after the failure of Silicon Valley Bank | TRAIN |
| 2023-10-16 | false news report that a Bitcoin ETF was approved | TRAIN |
| 2024-01-09 | false post from the hacked SEC account about ETF approval (a man was sentenced for it in May 2025, US Department of Justice) | TRAIN |
| 2024-08-05 | worldwide sell-off | DEV |
| 2025-02-21 | theft at the Bybit exchange | DEV |
| 2025-10-10 | record wave of liquidations | TEST: shown only after TEST was opened |
- All eight days are shown for both coins, whatever the score does, each beside the day one week earlier.
- TRAIN and DEV days are scored in full with the models of the time block that never saw them (the out-of-fold models of M1), with the frozen weights and levels.
- Shown per day: price, Integrity Score, minutes in WATCH and ALERT.
- Note of 2026-12-28, before any of these pictures was drawn: the score now has monthly models (protocol M4) and detectors that the out-of-fold models of M1 do not cover.
  `python -m c03 figures` therefore draws the two DEV days and, once TEST is opened, 2025-10-10, all from the stored scores. The five TRAIN days are still owed: they need models that were trained without them.

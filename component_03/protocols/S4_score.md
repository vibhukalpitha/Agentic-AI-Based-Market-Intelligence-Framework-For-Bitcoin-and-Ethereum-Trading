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
Not run yet.

## Changes after freeze
Both made on 2026-12-26, before any fused score was measured on DEV, CAL, TEST, the 52 pumps or V2:
- Candidate MEAN3 added. In the small check of M1 round 2 it was as good as MEAN and it is simpler.
  Two-layer rules (alert when either a price rule or the models are extreme, sharing one budget) were tried in the same check and rejected: they did not beat the plain means.
- The detectors come from M1 round 2 (or round 1, by the rule written there). Round 2 models have seen real pumps of 2018 to mid 2019, so H-S5 and V2 test later pumps. The round 1 models are scored beside them in V2 as the synthetic-only reference.

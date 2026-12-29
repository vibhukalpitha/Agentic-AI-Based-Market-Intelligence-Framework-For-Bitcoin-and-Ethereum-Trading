# Protocol E1: explanation, uncertainty and similar context (S5)
Written: 2026-12-27, before the code ran on any real minute. TEST is closed. Settings: `configs/evidence.yaml`. Everything is decided on DEV; the same table is made once on TEST after the score was opened there, and that table counts.

## A. Which signals mattered (`src/c03/explain/`)
Exact Shapley values of the three feature groups (trade flow, volume and rush orders, price move) for the **fused** score, so all detectors and the fusion are explained together ([groupShapley, Jullum et al. 2021](https://arxiv.org/abs/2106.12228); interventional values: [Janzing et al. 2020](https://arxiv.org/abs/1910.13413)).
A group that is left out takes the values of 64 normal stretches from the last 90 days the models know. With three groups all 8 combinations are computed.
Model shares: the detectors of the leading channel, by their ranks.

**Truth:** a planted event and the same real day without it are known minute by minute. The group whose values the event changed most (mean absolute difference of the squashed z-values over the event) is the right answer. The minute that is explained is the one with the highest fused score inside the event.

| ID | Statement | Pass |
|---|---|---|
| H-X1 | the group with the largest contribution is the group that was changed most | share of right answers above always naming the most frequent group, 95% interval over days of the difference above 0 |
| H-X2 | the named group really carries the score | replacing it by normal values lowers the score more than replacing one of the other two: 95% interval above 0 |
| H-X3 | the answer does not depend on the drawn normal stretches | same top group with 64 other stretches in at least 90% of the events |
| H-X4 | the explanation depends on what the model learned (sanity check: [Adebayo et al. 2018](https://arxiv.org/abs/1810.03292)) | with random weights in the transformer its own top group agrees with that of the trained one in at most 60% of the events |

Also shown: right answers when the group with the largest z-value is named, a rule without any model.

## B. How sure (`src/c03/uncertainty/`)
Decision per minute: **normal**, **cannot tell** (WATCH: between the two levels) or **abnormal** (ALERT). The p-values are conformal, so the error rate of "abnormal" on normal minutes is set, not hoped for (H-S6 and H-S7 test that on real days).
Evidence level from four checks: rare (p at most 0.001), lasting (WATCH or ALERT in 3 of the last 5 minutes), models agree (at least 2 detectors at a rank that 1 of 100 normal minutes reaches), data clean (last 15 minutes). Four checks STRONG, three MODERATE, fewer LIMITED. **Design choice:** the checks are published ideas, the way they are combined is ours; so it is tested:

| ID | Statement | Pass |
|---|---|---|
| H-U1 | more evidence means more right alerts | on the days with planted events, share of alert episodes that touch an event: STRONG minus LIMITED, 95% interval over days above 0, and MODERATE not below LIMITED |

These shares are no probabilities for real life: the planted days hold far more events than real days. Only the order counts. No probability is shown to the user.

## C. Similar moments (`src/c03/similar/`)
A stretch is described by the inner state of our own sequence transformer (learned), and the nearest earlier stretches of the same coin are shown with what followed. Only stretches that ended at least an hour before the asked stretch began, at least a day apart from each other.
Compared with: mean and spread of the features over 30 minutes (no learning), and random stretches.
Test: a planted DEV event asks; the library holds the planted TRAIN events, each to its last minute, and 20,000 normal TRAIN stretches; an answer is right when it is an event of the same family.

| ID | Statement | Pass |
|---|---|---|
| H-C1 | the learned description finds more of the same kind than the description without learning | precision of the 5 nearest, difference, 95% interval over days above 0 |

If H-C1 fails, the description without learning is used. Wording for users: context, not a forecast. The time warping distance of the master report is left out: too slow for every minute of five years.

## Additions of 2026-12-28, before the code ran on any real minute
Reading the code again after TEST of the score was opened showed three gaps. The settings, the hypotheses and their limits stay as they are.
- **TEST uses the models of each event's own month** (`MonthScorer`), exactly those that scored it on 28 December. The released version of 1 December 2026 took its recent normal minutes from November 2026, so it is not a fair judge of the TEST months.
- **DEV uses the released version**, because no ranks were stored for the months of DEV. It knows normal minutes of later months; DEV is therefore only the rehearsal and TEST counts, as written at the top.
- **The week before a planted day is scored by the same models as the day itself.** On TEST these are the stored scores. On DEV that week is computed again with the released version; before, scores of two model versions would have been mixed in one p-value. The ALERT level of a minute stays the stored one.
- **Similar moments on TEST** are described by the models of October 2025, the first month, which saw no TEST day.
- Finished parts are stored, so a stopped run goes on. A result that exists is not computed again.

## Result (2026-12-29, Colab CPU, code cf0eca6)
All six hypotheses passed on DEV (released version 2026-12-01, 160 events) and on TEST (the models of each month, 320 events, measured once). TEST counts.

| ID | TEST | DEV |
|---|---|---|
| H-X1 | right group in 74%; always naming volume and rush: 49%; largest z-value: 61%; difference to always naming [0.203, 0.312] | 75%, 48%, 58%, [0.225, 0.331] |
| H-X2 | extra fall of the score 0.908 [0.864, 0.953] | 0.993 [0.895, 1.092] |
| H-X3 | same group in 99% | 99% |
| H-X4 | same group with random weights in 52% (limit 60%) | 47% |
| H-U1 | right alerts: LIMITED 69%, MODERATE 90%, STRONG 99% (42, 89, 138 episodes); STRONG minus LIMITED [0.128, 0.469] | 53%, 81%, 97% (32, 64, 73); [0.255, 0.633] |
| H-C1 | precision of the 5 nearest: learned 0.871, without learning 0.312, random 0.011; difference [0.510, 0.611] | 0.874, 0.364, 0.011; [0.447, 0.574] |

**What it means, and what it does not**
- The named signal group is wrong in about one of four events. It is a hint where to look, not a cause.
- With random weights the transformer's top group agrees in half of the events. Much of an explanation therefore comes from the data itself, not only from what was learned.
- The shares of H-U1 come from days full of planted events. Only the order LIMITED, MODERATE, STRONG may be used. "STRONG alerts are 99% right" may not be said about real days.
- H-C1 has an advantage built in: the transformer was trained on these six families and on the TRAIN events in the library. It shows that later events of the same kinds are found again, not that real moments that are shown together had the same cause. The learned description is used.
- The evidence level orders alerts by being right (H-U1), but not usefully by impact (protocol R1, H-R2). Both are reported.

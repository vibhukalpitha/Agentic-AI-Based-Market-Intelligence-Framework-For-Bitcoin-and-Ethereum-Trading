# Protocol M6: learn a new kind of manipulation from a few confirmed examples
Written: 2026-12-27, before its code and before any DEV or TEST result of it. Known at this time: scoring round 3 without the monthly refresh (`results/S4_round3.md`). TEST is closed.

## Why
For kinds it was never shown, the score finds 0.42 of the planted events on DEV. For pump and dump the simple rule `max_z` finds 0.92 and the score 0.39. Over all six unseen families the rule finds 0.30.
The author does not want a rule inside the score, so the rule stays a baseline and learned ways were searched.

## Screening (small models, five unseen families, 2 false episodes per symbol-day)
Days: 26 symbol-days of summer 2023, 20 of August 2024, 20 of February and March 2025. These days were used in M2 to M5 before, so everything here is a hint and no proof.

| Idea | Result | Decision |
|---|---|---|
| Other ways to join the detectors: autoencoder as its own channel, all detectors in own channels, Cauchy combination, largest value inside the scan | -0.074 to +0.008 against SEQ4_S | dropped |
| `max_z` as its own channel | -0.094 (2023), +0.007 and +0.037 (old models), +0.003 and +0.006 (refreshed) | dropped, also because it is a rule |
| Learned fusion that is trained on families hidden from the detectors (nested, trained in 2023, tested later) | -0.08 to -0.29 against SEQ4_S | dropped: what it learned in 2023 did not hold later |
| Normal minutes of the pump coins make XGBoost blind for pumps | without them F1 changes by 0.02 at most | not the cause |
| Larger made-up disturbances for the transformer (up to 30 instead of 10), one seed | -0.010 to +0.008 | dropped |
| Monthly refresh (M4) | F1 0.81 to 0.89 (Aug), 0.74 to 0.85 (Feb); all five 0.42 to 0.51 and 0.47 to 0.57 | runs now with the full models |
| **A few confirmed examples** of the new kind: XGBoost is fitted again with them and gets its own channel | see below | this protocol |

Refreshed models; examples from the first five days, test on the last five days, mean of three draws. Mean over the five families:

| Confirmed examples | 0 | 1 | 3 | 5 | 10 |
|---|---|---|---|---|---|
| Aug 2024 | 0.512 | 0.538 | 0.568 | 0.552 | 0.584 |
| Feb and Mar 2025 | 0.601 | 0.635 | 0.702 | 0.723 | 0.755 |

SEQ4_S without the extra channel and without examples: 0.548 and 0.606. F3 and F6 gained nothing in August. Two layouts were compared (new XGBoost inside SEQ4, or as its own channel).
The idea is known: few labelled anomalies ([DRA, Ding et al., CVPR 2022](https://arxiv.org/abs/2203.14506)), feedback of an analyst ([Das et al.](https://arxiv.org/abs/1809.06477)).

## Plan
1. When a person confirms an alert as a new kind, its minutes join the training of XGBoost at the next monthly refresh with the weight of one full family. The new model is a third channel; all channels share one budget of false alerts.
2. **Test on DEV,** after the decision about M4: for every family, all models are those that never saw it. 0, 1, 3, 5 or 10 of its version A events before 2024-12-01 are the confirmed examples (three draws). Scored are the events of version B from 2024-12-01 on, and the clean days of the same months.
3. **H-K1:** with 5 examples the mean recall over the six families is higher than with the score without examples (paired over events, 95% interval over days above 0).
   **H-K2:** with 5 examples pump and dump is found at least as often as by `max_z` on the same events. Both are reported whatever comes out.
4. Results with examples are never called "unseen". The table shows 0 examples (unseen) and 1 to 10 examples side by side.
5. Adopted if H-K1 passes and the recall of shown families falls by at most 0.02. TEST repeats the comparison once.
6. **Risk:** a wrongly confirmed alert teaches a wrong pattern. The confirmation is stored with person, time and model version, and can be taken back; the next refresh then runs without it.

M5 said that round 3 is the last round on DEV for the choice of the score. This protocol does not choose among the candidates again; it tests one fixed addition.

## Result
Not run yet.

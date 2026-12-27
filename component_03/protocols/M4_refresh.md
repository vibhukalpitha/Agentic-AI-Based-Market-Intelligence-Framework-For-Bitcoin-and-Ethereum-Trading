# Protocol M4: keep the models up to date with the market
Written: 2026-12-26, after the interim DEV lines of protocol M2 (SEQ4: shown 0.863, unseen 0.372, real pumps 1.000; MEAN3: 0.700, 0.161, 1.000) and before any code for this protocol. TEST is closed.

## Why
The small check of M2 found 0.71 of the unseen events, the full DEV run 0.37. The small check was made on days right beside its training days (summer 2023); DEV starts after TRAIN and runs for nine months.
The same small models, unchanged, were therefore run on real days inside DEV (BTC and ETH, ten days each time, events planted by the same code, models of the small check, 2 false episodes per symbol-day).
"Refreshed": the same models trained on for 400 steps (transformer) or fitted again (XGBoost, autoencoder, co-movement) with half of the normal minutes from the 4.5 days just before the test days. No event of these days is used.

| Mean recall on five unseen families (F2 not measured) | 4 to 13 Aug 2024 | 23 Feb to 4 Mar 2025 |
|---|---|---|
| SEQ4, models as they were | 0.28 | 0.21 |
| SEQ4, refreshed | 0.39 | 0.49 |
| SEQ4 and co-movement, as they were | 0.27 | 0.21 |
| SEQ4 and co-movement, refreshed | 0.44 | 0.51 |

Control with equal training (transformer trained from the start for 1,000 steps, unknown job only, all six families): 0.22 without and 0.37 with the recent days (Aug), 0.12 and 0.34 (Feb).
Reading: the small models fall by as much as the full ones, so the change of the market over time explains most of the gap, not the full training. Recent normal minutes win back a part. F3 and F6 stay weak.
Known in the literature as a shift of what is normal ([Kim et al., AAAI 2024](https://arxiv.org/abs/2312.11976)); regular retraining helped in most of the tests of [OML-AD](https://arxiv.org/abs/2409.09742).
Limits: one model each, two periods, DEV days were looked at. Only TEST can confirm.

## Plan
1. **Refresh:** at the start of every month, each model continues from its last state with normal minutes up to the day before: half from the last 30 days, half from TRAIN; the labelled TRAIN events stay as they are.
   Nothing of the month that is scored, and no planted event outside TRAIN, is ever used. The live service will do the same.
2. The ranks are fitted again after every refresh, on the same mix of normal minutes.
3. **Rule (DEV):** the refresh is adopted if the mean of shown, unseen and real pumps of the chosen candidate rises by at least 0.02 against the same candidate without refresh, and real pumps fall by at most 0.02.
4. The candidates of protocol M3 (co-movement, graph network with and without edges) are trained and compared **with** the refresh, in the same run. This replaces the training of M3 without refresh; its rules H-G1 and H-G2 stay.
5. Risk: a manipulation that lasts for weeks could be learned as normal. Half of the normal minutes therefore always comes from TRAIN, and the score of the model without refresh is kept beside it as a check.

6. **Details fixed with the code (2026-12-27, before the first run):** the transformer and the graph networks take 400 more steps per month; XGBoost, the autoencoder and the co-movement score are fitted again.
   Ranks: up to 30 days of recent normal minutes and as many from TRAIN. The pumps of 2019 are scored with the models of the last DEV month. CAL months use their own models. Only the four SEQ4 candidates are compared, because the others are not improved by M2.
   "The same candidate without refresh" comes from `score dev` of the same round. On ties at three decimals a family does not count as above a rule.
   If the refresh is adopted, TEST stays closed until the code for the TEST months exists.

## Result
**Adopted** (2026-12-27, DEV). SEQ4AG is chosen: mean 0.842 against 0.716 for the same candidate without refresh (+0.126), real pumps 1.000 in both. Unseen recall 0.595 against 0.367.
H-S4 with the refresh: above the best simple rule in 5 of 6 unseen families. Table: `results/S4_round3_refreshed.md`. TEST follows with protocol `T1_test.md`.

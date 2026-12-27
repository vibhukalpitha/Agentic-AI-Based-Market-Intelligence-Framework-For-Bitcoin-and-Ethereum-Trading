# Protocol M3: does a temporal graph network add anything?
Written: 2026-12-26, before any graph model was trained. Reason: the proposal names a T-GNN with a with/without test; the master report removed it because there is no order book for TRAIN.
A graph without the order book is possible: the 22 trade features are the nodes, and the edges say how they move together (GDN, Deng and Hooi 2021; MSCRED, Zhang et al. 2019).

1. **Data:** the small check of protocol M2 (TRAIN days only: 139 clean symbol-days for training; 624 events and 26 clean symbol-days for the test, 2 false episodes per symbol-day). These test days were used for M2 before, so this is a screening and no proof.
2. **Candidates.** None is shown a manipulation family, so all six are unseen.
   | Name | What it is |
   |---|---|
   | A | co-movement matrices of the features over 5, 15 and 30 minutes; error after a PCA learned on normal minutes. Two forms: with size (inner products, as MSCRED) and pure correlation |
   | B | small T-GNN: one GRU per node over 64 minutes, then attention between nodes with edges that change every minute; trained on the generic disturbances of M2 (2 seeds) |
   | B-forecast | the same network trained to predict the next minute (GDN style) |
   | B-no-edges | B with every edge removed: are relations used at all? |
3. **Rule.** Added to SEQ4 as a fifth equal rank, a candidate is worth a full training if the mean recall on unseen families (family left out of XGBoost and of the transformer) rises by at least 0.02
   and the recall on shown families falls by at most 0.01. B must also beat A and B-no-edges on its own mean recall over the six families.
4. A failed T-GNN is reported as tested and not adopted. If it passes, it enters as a dated change of protocol M2 before TEST is opened.

## Result of the screening (2026-12-26)
Recall on unseen families at 2 false episodes per symbol-day. "Alone": the candidate as the only score. "With SEQ4": added as a fifth equal rank. T-GNN rows are the mean of 2 seeds, B-forecast is one seed.

| Candidate | alone | with SEQ4 | F1 | F2 | F3 | F4 | F5 | F6 | shown families |
|---|---|---|---|---|---|---|---|---|---|
| SEQ4 (nothing added) | | 0.708 | .96 | .93 | .26 | .94 | .75 | .41 | 0.958 |
| A, correlation | 0.432 | **0.778** | .96 | .99 | .56 | .94 | .81 | .41 | 0.952 |
| A, with size | 0.395 | 0.730 | | | | | | | 0.948 |
| B, T-GNN | **0.598** | 0.752 | .97 | .98 | .32 | .95 | .79 | .50 | 0.953 |
| B-no-edges | 0.452 | 0.737 | .97 | .98 | .31 | .95 | .73 | .48 | 0.948 |
| B-forecast | 0.275 | 0.640 | .97 | .89 | .22 | .96 | .56 | .24 | 0.947 |
| A (correlation) and B together (not a candidate above; looked at afterwards) | 0.643 | 0.803 | .98 | .99 | .56 | .93 | .84 | .52 | 0.948 |

Paired differences of the family mean, 95% interval over redrawn events (events of one day are not independent, so the real intervals are wider):
A minus nothing +0.070 [0.049, 0.091]; B minus nothing +0.043 [0.025, 0.061]; B minus B-no-edges +0.014 [0.000, 0.029] with SEQ4 and +0.147 [0.118, 0.178] alone; A and B minus A +0.024 [0.008, 0.040].

**A (correlation) passes, B passes, B-forecast fails, A with size fails** (its recall on shown families falls by a little more than 0.01).
- In these runs the edges helped the graph network when it worked alone (see the repeat below). Inside the whole score most of B's gain also comes without edges.
- The simple statistic A adds more to the score than the T-GNN; the T-GNN adds a little on top, mostly on drift (F6).
- The two seeds of B differ a lot alone: 0.627 and 0.480.
- On 73 real small-coin pumps A finds 0.11 and B 0.01: neither is a pump detector. Adding them must not cost real pumps; this is checked below on the 52 development pumps.
- All numbers are optimistic: the test days were used before.

**Repeat with the code of this repository** (`models/graph.py`, same small data and size, one seed each, run after the table above): B alone 0.502, B-no-edges alone 0.538.
So the gain from the edges did not come back. Over all three seeds: with edges 0.627, 0.480, 0.502; without 0.440, 0.410, 0.538. The seeds differ as much as the two designs,
and the intervals above do not include that. "The edges help" is therefore **open**, not shown; H-G2 below decides it with three seeds each on the full data.

## Full training (written 2026-12-26, before any DEV result of protocol M2 was seen)
1. A is fitted and B and B-no-edges are trained (3 seeds each) on the normal TRAIN minutes of BTC and ETH, with the disturbances of M2. No family is shown, so the same models serve every left-out family.
2. The S4 choice is repeated once as scoring round 2 with three more candidates after the four of M2: SEQ4A (SEQ4 and A), SEQ4G (SEQ4 and B), SEQ4AG (both), each with equal ranks. The rule stays: mean of shown, unseen and real pumps on DEV, ties within 0.01 go to the simplest.
3. **H-G1:** on DEV, unseen recall of SEQ4AG is above SEQ4A (all events, paired, 95% interval over days above 0). **H-G2:** B alone is above B-no-edges alone on DEV A (same test). Both are reported whatever the choice is.
4. If the rule does not choose a candidate with B, the T-GNN is reported as tested and not used in the score.

## Result of the full training
**Without the refresh (2026-12-27, DEV): H-G1 failed** (0.369 against 0.362, [-0.037, +0.050]) and **H-G2 failed** (0.256 with and without edges, [-0.044, +0.044]). No candidate with the graph network is chosen.
Table: `results/S4_round3.md`.

**With the refresh (2026-12-27, DEV), the final comparison: H-G1 passed** (0.594 against 0.550, [+0.019, +0.075]), **H-G2 failed** (0.375 with edges, 0.412 without, [-0.113, +0.031]).
SEQ4AG is chosen, so the T-GNN and the co-movement score are part of the Integrity Score. The edges, however, bring no measurable gain. Table: `results/S4_round3_refreshed.md`.

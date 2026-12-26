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

## Result
Not run yet.

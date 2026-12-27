# Protocol M7: a new model version every month, released only after its checks
Written: 2026-12-27, before the first real run. Settings: `configs/release.yaml`. The training itself is that of protocol M4.

`python -m c03 retrain --month 2027-01-01` does everything in one go:
1. **Data check:** the features must reach the last day before the month.
2. **Training:** the transformer and the graph networks of the live version go on for 400 steps, the others are fitted again. Half of the normal minutes comes from the last 30 days, half from TRAIN.
   Minutes of alerts that a person confirmed as **manipulation**, and of alerts still marked **unclear**, are never used as normal minutes. Alerts confirmed as **normal** stay in, so the models learn from false alarms.
   Learning from confirmed manipulation as labelled examples is protocol M6 and is decided there.
3. **Version:** detectors, tail ranks, fusion and levels are written to one folder that is never changed again.
4. **Checks against the live version**, on the same data:

| Check | Pass |
|---|---|
| known abilities are kept | recall of the planted DEV events at the same share of alerts on normal DEV minutes: at most 0.05 below the live version |
| the last week looks normal | share of the last 7 days above the ALERT level at most 5 times the level (ranks against the week before) |
| speed | one minute of one coin in at most 2 seconds on this computer |

5. **Release** if all three pass; otherwise the live version stays and the reasons are stored beside the new one. `python -m c03 versions rollback` goes back to the version before.

**Limits:** the DEV events were used to choose the design, so the first check only guards against losing something, it is no proof of quality. The last week belongs to the days the new version learned from; the check finds broken models, not small losses.
A manipulation that nobody notices for weeks could be learned as normal; the TRAIN half of the normal minutes limits that.

## Result
Not run yet: the live version comes from the frozen score.

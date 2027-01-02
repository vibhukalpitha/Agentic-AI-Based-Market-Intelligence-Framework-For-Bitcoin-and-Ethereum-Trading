# Protocol N2: version 2 of two parts that failed
Written 2027-01-02, before any result of version 2. Wanted by the author: repair what can be repaired, then open the real pumps. Settings: `configs/version2.yaml`. Code: `src/c03/engine/version2.py`, `src/c03/pattern/gate.py`.
**The old results stay: H-S7 and H-N3 failed and are reported as failed.** Version 2 is a new claim with a new test. The Integrity Score, its detectors and ranks are not changed.

## 1. Fresh days
TEST (to 30 November 2026) is used up. No minute from 1 December 2026 on was scored for any result of this project, and no result about it was seen: every evaluation in the code ends at the last day of TEST, and the models of version 2026-12-01 were trained up to 30 November. So December 2026 can serve as a new test, **once**.
It is one month of two coins. What it can show is written in section 4.

## 2. ALERT level (H-S7)
Version 1: p <= 0.0034, fixed. 9 of 28 TEST months had too many alerts. In protocol H7 the adaptive level ([Gibbs and Candes 2021](https://arxiv.org/abs/2106.00170)) brought 26 of 26 months of DEV and CAL into the band but had 2.23 episodes per day, limit 2.
Version 2: the same adaptive level (same step), a little stricter.
- **Choice on DEV and CAL:** the largest level from 0.0010 to 0.0034 with at most 2 episodes per symbol-day in DEV **and** in CAL, each alone, and at least 80% of the symbol-months inside 0.7 to 1.3 times that level. WATCH keeps its ratio to ALERT.
- **Price of it:** the share of planted DEV events that reach ALERT may fall by at most 0.02 against version 1. Otherwise version 1 stays.
- The adaptive level pulls the share to the plan by construction. So the months alone are an easy test; the episodes and the events that are still found are the hard part.
- The chosen level is also shown on the TEST months. That is a second look at used days: an illustration, no proof.

## 3. Names for patterns nobody has shown (H-N3)
Version 1 gave a name to 75% of the F8 alerts. Two additions are tried, alone and together:
- **Distance:** a name is given only if the moment is not too far from the known events of that pattern: mean distance to its 5 nearest different events ([Sun et al. 2022](https://arxiv.org/abs/2204.06507)), as a conformal p-value over whole days, like the other p-values of protocol N1.
- **Mixtures:** the class "none" also learns from events in which a random third to two thirds of the features come from another pattern of the same day. The idea is that of placeholders for unknown classes ([Zhou et al. 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Zhou_Learning_Placeholders_for_Open-Set_Recognition_CVPR_2021_paper.pdf)); mixing feature groups of planted events is a DESIGN CHOICE.
- **Choice on planted DEV alerts** (40 settings): each of the six patterns is left out of the training in turn and then asked. Among the settings with at least 80% right names and at least 60% of all alerts named and right (version 1: 90%), the one that refuses most of the left-out patterns, mean of the six; within 0.02 the first in the list. It goes on only if that mean is at least 50%.
- More refusals cost names of known patterns. Both numbers are shown.
- F8 is not used for anything here.

## 4. December 2026, once
Runs only for a part that passed on DEV, after its settings are fixed. Scored by model version 2026-12-01.
**Two new patterns**, defined now, never used in training or for any choice. Both are described in [Regulation (EU) 2016/522, Annex II](https://www.legislation.gov.uk/eur/2016/522/annexes), section 1. The sizes are DESIGN CHOICES in the units of the other families.
| | F9 marking the close | F10 floor or ceiling |
|---|---|---|
| Idea | one-sided trading just before a reference time, to move the price that is used there | somebody absorbs all trades of one side, so that the price does not pass a level |
| Place | ends exactly at a full hour (UTC), the hour nearest to its time slot | its time slot |
| Minutes | last 3, 5 or 10 | 15, 30 or 45 |
| Volume, robust z | 1, 2 or 3 in the last minute, rising towards it | 1, 2 or 3 in every minute |
| Side | 90% on one side, buy or sell by chance | 90% of the added trades against the level |
| Price | moves 3, 6 or 10 times the usual one-minute move, fades within 10 minutes afterwards | 90% of the real movement from the start price is taken away; afterwards it returns to the real price |
20 symbol-days with F9 and F10 and 20 other symbol-days with the six known patterns, 8 events each, versions A and B as in S-R1. Nothing is planted into the days that count the alerts of section 2: those are all untouched minutes of the month.

| ID | Statement | Pass |
|---|---|---|
| H-L1 | version 2 keeps the plan in December | both symbol-months inside 0.7 to 1.3 and at most 2 episodes per symbol-day |
| H-N5 | F9 and F10 get no name | "no clear match" in at least half of their alerts, both patterns together, version A |
| H-N6 | known patterns keep right names | at least 80% of the shown names, version A |
| H-S11 | the score finds the two patterns nobody has shown | more than the best simple rule at 2 false episodes per symbol-day: 95% interval of the difference above 0, version A |
Each pattern alone and version B are shown without a verdict. Everything is reported, also what fails.

**What one month can show.** H-L1 has two symbol-months. H-S7 asked for 80% of 28. So a pass means "no contradiction on fresh days", **not** "repaired for good". January and February 2027 are added in the same way when they are over, with nothing changed; each month is reported.
H-N5 to H-N6 rest on planted events and are as strong as the other tests of that kind. F9 and F10 are two patterns, not all unknown ones.

**Release:** a part goes into the system only if it passed on DEV and its December test does not fail (H-L1 for the level; H-N5 and H-N6 for the names). Otherwise version 1 stays in the system and the attempt is reported.

## 5. The real pumps afterwards
The pumps from 2020 onward stay closed until section 4 is done. H-V1 to H-V4 and H-V7 judge the score, which does not change. H-V5 (names) and H-V6 (ALERT level) judge whichever version is released then. That version is written into protocol V2 before the opening.

## Result
Not run yet.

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
- **Change of 2027-01-02, before any DEV result was seen:** the author counts a lost name on a known pattern as a real loss. 60% is too low a floor. Only settings that keep at least **80%** of all known-pattern alerts named and right may go on (version 1: 90%). If none of them refuses half of the left-out patterns, version 1 of the names stays.
  The run itself still prints its choice at 60%, because it was handed over before; that choice is not used. Names lost on known patterns and wrong names avoided are shown side by side, and the author decides before December is opened.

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

## Result of round 1 (2027-01-02, Colab CPU, code 5d394eb, settings b185f938a91d, model version 2026-12-01)
**ALERT level: failed on DEV.** The largest adaptive level that keeps both limits is 0.0027: 18 of 18 DEV months and 12 of 12 CAL months inside, 1.95 and 1.65 episodes per day. But only **0.569** of the planted DEV events still get an ALERT, against 0.850 with the released level; at most 0.02 less was allowed. A second look at TEST (no proof): 28 of 28 months, 1.53 a day. By the rule version 1 stays.

**Names:** at the floor of 60% the run chose mixtures, alpha 0.05, strange 0.2: names on 61% of 140 known alerts, all right; 82% of the left-out patterns refused (version 1: 90% named and right, 37% refused). That choice is **not used**: the author's floor is 80% (section 3). None of the eight printed settings keeps more than 71%; the others are in the stored result.

## 6. Round 2 (written 2027-01-02, after round 1 and before it ran)
**Why the level failed.** The adaptive level falls by 5% of its base with every ALERT minute. Twenty ALERT minutes in a row bring it to zero, and one step back up takes hours. So after one long event the system is nearly blind for the rest of the day. The planted days hold eight events each, which makes this look worse than on a real day, but a manipulator could use it: a loud event first, the real one afterwards. This follows from the formula.
**Level with a floor:** the same adaptive level, but never below 25%, 50% or 75% of its base; base 0.0020 to 0.0034 in steps of 0.0002. The floor is a DESIGN CHOICE.
- Same two limits as in section 2, on DEV and on CAL. Among the settings that keep them, the one with the most planted DEV events found. Same condition: at most 0.02 below the released level (0.850), measured as before with all eight events of a day.
- Also shown, without a verdict: every event judged as if it were the only one of its day.
- This is the last round for the level. If it fails, version 1 stays, H-S7 stays a known weakness, and December is not used for it.

**Names:** nothing is trained again. The 40 stored settings of round 1 are read with the floor of 80%; same rule otherwise. The best setting for 85%, 80%, 75% and 70% is shown beside it, so that the author sees what every lost name buys.
**The author decides about the names before December is opened.** A floor below 80% could only be taken by the author and would be written down as such.

## Result of round 2 (2027-01-02, Colab CPU, code 0201efa, settings 2668f9e39f82, model version 2026-12-01)
**ALERT level: failed again, closed.** Best setting that keeps both limits: floor 0.75, level 0.0022 (DEV 14 of 18 months and 1.87 episodes a day, CAL 11 of 12 and 1.54). It finds 0.700 of the planted DEV events, 0.800 when every event is judged alone, against 0.850 with the released level. By the rule version 1 stays, H-S7 stays a known weakness, **H-L1 is dropped** and December is not used for the level (its alerts are shown without a verdict).

**Names,** 140 alerts on known patterns:
| Floor | Mixtures, alpha, strange | Get a name | Right of the named | Named and right | Left-out patterns without a name | F1, F2, F3, F4, F5, F6 |
|---|---|---|---|---|---|---|
| version 1 | no, 0.1, 0 | 94% | 96% | 90% | 37% | 58, 26, 64, 0, 8, 67% |
| 85% | no, 0.1, 0.05 | 91% | 98% | 89% | 62% | 96, 93, 82, 20, 12, 72% |
| 80%, choice of the rule | no, 0.05, 0.05 | 83% | 100% | 83% | 65% | 96, 93, 91, 24, 42, 44% |
| 75% | yes, 0.1, 0.05 | 78% | 100% | 78% | 69% | 96, 93, 96, 24, 50, 56% |
| 70% | yes, 0.05, 0.05 | 71% | 100% | 71% | 76% | 96, 93, 100, 28, 67, 72% |

The 85% row is version 1 (same trees, same alpha) plus the distance check. Sweeps (F4) and trading at an unusual hour (F5) still get a wrong name most of the time when nobody has shown them: in the features they look like other patterns.

## 7. How December is run (written 2027-01-02, before the author's choice and before any minute of December was scored)
- **The author chose the 85% row on 2027-01-02, 07:23 UTC, before December was opened** (no mixtures, alpha 0.1, strange 0.05; `configs/version2_choice.yaml`, frozen). The written rule (floor 80%) picks another row, so this is a **decision of the author**, made after seeing the DEV table and not the December data: the row of the rule refuses 3 points more of the unknown patterns and loses 6 points of right names on known ones. The pass marks of H-N5 and H-N6 stay as they were.
- Days: seed 20270102, 2 to 31 December 2026 (one day of embargo), 10 coin-days per coin with F9 and F10 and 10 other ones with F1 to F6 (`configs/december.yaml`, code `synth/injectors.py`).
- Each coin's week before December is scored by the same model version, as it would be live. Recall at 2 false episodes per symbol-day uses the untouched minutes of December; the simple rules are the four of the main TEST and the best of them is taken after the fact, which favours the rules.
- F9 chooses its own start so that it ends at the hour; its price is back after 10 minutes. F10 gives the price back over the usual 60-minute tail.
- Opened once: a stopped run goes on, another setting is refused (`engine/december.py`).

## Result of December 2026 (2027-01-02, code 94a8690)
H-N5 **failed** (34% without a name, needed 50%), H-N6 passed (99%), H-S11 passed (+0.844 [+0.750, +0.928]). By the release rule **version 1 of the names stays**; with round 2 version 1 stays in both parts. No further round. All numbers: `results/S8_december_2026.md`.

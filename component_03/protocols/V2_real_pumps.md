# Protocol V2 and V3: real data (S6)
**Final on 2026-12-30, frozen on 2027-01-02.** In between the author wanted a version 2 of the ALERT level and of the names (`protocols/N2_version2.md`). Both were tried and neither was released.
**On trial are therefore:** model version 2026-12-01 with its score, **version 1 of the names** (H-V5) and **version 1 of the ALERT level**, p at most 0.0034, fixed (H-V6). No hypothesis, limit or list was changed since 2026-12-30.
No pump from 2020 onward was downloaded, counted or looked at. They are opened once, by the author, who starts `colab/s6_open.py`. Settings: `configs/validation.yaml`, `configs/pump_lists.yaml`.
`python -m c03 validate rehearse` runs the same measurement on the 52 pumps of July to December 2019. They are development data: weaknesses may be found and repaired there, nothing is proven.

## V2. Real pumps
**Events of the verdict:** all Binance pumps against BTC from 1 January 2020 onward in the public list of [La Morgia et al.](https://github.com/SystemsLab-Sapienza/pump-and-dump-dataset) (messages of Telegram groups that announced a pump), at the version that was fixed in S2. Pumps of two more lists are judged apart ("More lists" below). The pumps before July 2019 were used for training, those of July to December 2019 for choices. No model, limit or choice has seen a later one.
An event is left out only if Binance has no complete trade files for the coin on that day and the 7 days before (those are listed), or if its coin had another listed pump in the 3 days before (counted).

**What is judged:** the released model version as it is (score SEQ4AG, detectors, ranks, fusion) and the released names of patterns. Nothing is trained, chosen or set with these pumps.

**How (the same as for the 2019 pumps, protocol M1, section 11):** every coin is scaled by its own past 7 days. Only minutes with trades are scored; earlier empty minutes count as usual. One limit per detector: at most 2 false episodes per coin-day over the 3 days before the events, all coins together.
Found = above the limit from 5 minutes before to 15 minutes after the announced time. Chance = the same window at the same time on the 3 days before. Intervals: bootstrap over coins.
The level of the live service (p-value against the coin's own scored week) needs two weeks of history and is not used here for H-V1 to H-V5; H-V6 uses it.

| ID | Statement | Pass |
|---|---|---|
| H-V1 | the Integrity Score reacts to real pumps | recall minus chance: 95% interval above 0 |
| H-V2 | with at most **0.2** false episodes per coin-day it finds more of them than the size of the one-minute price move alone | difference: 95% interval above 0. At 2 per day nearly everything finds nearly every pump; the budget was chosen by the price rule alone (repair round 1). On the 2019 pumps 0.885 against 0.827, so this may well fail |
| H-V3 | it is not clearly worse than that rule | recall at least the recall of price only - 0.05 |
| H-V4 | models that saw **only planted events** find real pumps (round 1 of protocol M1, each of XGBoost and transformer) | recall minus chance: 95% interval above 0, for both |
| H-V5 | the names of real pumps are right | at least 80% of the shown names of found pumps are "Pump-and-dump-like" |
| H-V7 | on pumps that only the two other lists hold, at 0.2 false episodes per coin-day, the score finds more than price only ("Decision on the lists") | difference: 95% interval above 0 |
| H-V6 | the ALERT level of the product, p-value against the coin's own past week, reacts to real pumps | ALERT at the pump minus the same time on the quiet days: 95% interval above 0. Pumps with complete files for 15 days before; the others are listed |

For H-V5 the minute with the highest score in the window is asked, with the released error rate. "No clear match" is no name; how often that happens is shown beside it.
Also shown, without a verdict: every detector alone; coins that had no pump in the training; recall by year; the limit set for each coin alone; minutes from the announcement to the first alert; which names the false alerts of the quiet days before get (if they are pumps as well, the name says little).

If only H-V3 passes and not H-V2, the text says "as good as a price rule on pumps", not "better". A failed hypothesis is reported as failed. **Opened once: nothing is changed afterwards.**

## V3. Is it only an alarm for volatility?
Untouched TEST minutes of BTC and ETH, scores as stored. Stress = the 1% of the hours with the highest realised volatility, per coin. Shown: which share of the ALERT minutes lies in these hours, and the same for a rule that flags the same number of minutes by the size of the price move.
TEST was opened before, so there is no verdict. It describes what the score is.

## What this can and cannot show
**It can show**
- that the system reacts to real, publicly announced manipulation it has never seen, on coins it was not made for;
- with H-V4, that learning from planted events carries over to real ones;
- whether the name "pump-and-dump-like" holds on real pumps.

**It cannot show**
- that real manipulation of **BTC or ETH** is found. The pumps are on small, thinly traded coins. Such a coin can be moved by one group; BTC and ETH cannot be in the same way. For BTC and ETH no public list of proven manipulation is known to us, so there only planted events have a truth, and known market days are illustrations (`results/S4_test.md`);
- anything about **wash trading, rush bursts, sweeps, unusual hours, slow drift, spoofing, layering or liquidity pulls** on real cases. No public labelled events of these exist for our data. They are tested with planted events only;
- a zero-shot test for the released models: pumps of 2018 and 2019 were in their training. Only H-V4 answers that;
- how many alerts of a normal day are manipulation. The list says when a pump was announced, not that nothing else happened, and the 3 quiet days may hold unlisted pumps;
- the number of false alerts on BTC or ETH. H-V6 shows the ALERT episodes on quiet days of small coins only.

## More lists (written 2026-12-30, before any price of these pumps was read)
Two more public lists: [Hu et al.](https://github.com/Bayi-Hu/Pump-and-Dump-Detection-on-Cryptocurrency) (SIGMOD 2023, January 2019 to January 2022, times in UTC) and [PumpSense](https://arxiv.org/abs/2605.09431) (IEEE ICBC 2026, to April 2023). Settings and exact versions: `configs/pump_lists.yaml`. Code: `src/c03/validate/lists.py`.
**No pump from 2020 onward was counted or looked at.** Everything below was found with the rows before 2020.

- **Times.** Of the Hu messages on Binance pumps of 2019, 186 match a Sapienza pump of the same coin within a day; 151 of them lie within 1 minute and 170 within 5 minutes.
  PumpSense writes the clock of the computer that exported the channel, not UTC. Compared with the two other lists each channel is ahead by one fixed number of whole hours (2 or 3), in summer and in winter. That number is taken away.
  Only channels with at least 5 matching pumps before 2020, at least 80% of them within 5 minutes, are used: 16 channels. The others are left out, also those that started after 2019.
- **One pump, one event:** messages about the same coin at most 60 minutes apart are one pump. The time comes from the first list that has it: Sapienza, Hu, PumpSense.
- **Left out:** other quotes than BTC, notes with "cancelled" or "postponed", and a pump whose coin had another listed pump in the 3 days before, because its quiet days would not be quiet. The number is shown.

**Are the new lists good enough?** (`python -m c03 validate lists`, 2019 only.) From July to December 2019 the new lists hold 46 pumps that Sapienza does not have. Nothing was trained or chosen with them.
Rule: a list is used for the later pumps if **price only** finds at least 80% of its pumps at 2 false episodes per coin-day. A wrong coin, exchange or time would show there. The rule never looks at our score.
The same run also gives H-V1 to H-V6 on these 46 pumps. That is a small first look at pumps nobody has used. It is reported whatever it says, and after it they are development data.
If a list fails, its name is taken out of `use`; the others stay.

### Decision on the lists (2026-12-30, after the check, before the opening)
Result: `results/S6_lists_2019.md`. Price only finds 0.600 (Hu) and 0.607 (PumpSense) of their pumps, so **both lists missed the rule of 80%.** The rule stays as written, and the score is not used as an argument for taking them in.
- **H-V1 to H-V6 are decided on the Sapienza list alone**, as planned from the start.
- The pumps from 2020 onward that only the two other lists hold are measured in the same run, apart, with their own limits. This differs from the sentence above ("its name is taken out") and is said openly. They answer one question that came up on the 45 pumps of 2019:
  **H-V7:** on pumps that only the two other lists hold, the score finds more than the price move alone, at 0.2 false episodes per coin-day. Pass: 95% interval of the difference above 0.
  These pumps were seen by nobody in this project, so the question is tested on fresh data. Everything else about them is shown and decides nothing.
- What stays open for H-V7: some of these entries may be wrong (coin, exchange or time). Wrong entries make both ways miss, so they lower both numbers. They cannot make the score look better than price only by themselves.
- A pump of the main list whose coin had a pump in **any** list in the 3 days before is left out. This rule knows no price and no score.

Expected: H-V2 may fail on the main list and H-V7 may pass. Then the text says exactly that: as good as a price rule on the pumps of the first list, better on the others. Neither replaces the other.

## Repair round 1 (written 2026-12-29, after the first rehearsal, before the second)
First rehearsal: `results/S6_rehearsal_2019.md`. The second one uses the same 52 pumps of 2019 (`python -m c03 validate level`, settings `configs/rehearsal.yaml`). **The Integrity Score, its detectors, ranks and levels are not changed:** they are frozen since TEST. Only how the later pumps are judged may change, by the rules below.

**A. Fewer false alerts.** Recall at 2, 1, 0.5, 0.2 and 0.1 false episodes per coin-day, from the stored scores.
Rule: H-V2 is asked at the largest of these budgets where **price only** finds at most 90% of the 2019 pumps. The rule looks at the price rule only, never at our score. If there is none, H-V2 stays as it is and the text says that pumps cannot decide it. H-V1, H-V3, H-V4 stay at 2.

**B. Detectors that find nothing.** Share of the quiet minutes at the largest value a detector gives, and how many of the 96 minutes before them were empty, beside the other quiet minutes.
The explanation "empty minutes" holds if at least 1% of the quiet minutes of `sequence_unknown` and `feature_graph` share the largest value and more minutes are empty before them than before the others. Whatever comes out, the score stays; the finding goes into the limits of the system (made for coins that trade every minute).

**C. The ALERT level of the product.** Files of 16 days instead of 8, so that the 3 quiet days and the pump have a scored week before them. p-value against that week, with the released levels, exactly as in the live service. Two versions of one setting: at least 50% of the week must have scored minutes (as released), or 10% (DESIGN CHOICE: the share that the scaling of the pump coins already asks for). Shown: ALERT and WATCH in the window of the pump, the same window on the quiet days, ALERT episodes per quiet day, traded minutes without an answer.
Rule: the product level is added to the judgement of the later pumps as **H-V6** (ALERT at the pump minus chance: 95% interval above 0) with the 50% version if it answers for at least 90% of the traded quiet minutes, otherwise with the 10% version. The choice uses the share of answers, not the recall. BTC and ETH trade every minute, so this setting changes nothing for them.
The large-trade sizes come from the 15 days before the event instead of 7; a longer file cannot give the same tiers.
Expected: more than two ALERT episodes per quiet day on such thin coins, because the level was set on BTC and ETH. It is reported as it is; no new level is set.

At most one more round after this one, also written down before it runs.

**Result of round 1** (2026-12-29, `results/S6_level_2019.md`): A gives **0.2** false episodes per coin-day for H-V2. B: both detectors sit at their largest value (99.5% and 74.7% of the quiet minutes), but "empty minutes" explains only feature_graph, so the explanation does not hold as written. C gives the **10%** version for H-V6: ALERT at 47 of 52 pumps, chance 0.019, 0.47 episodes per quiet day.
No second round is planned: what is left lies in the score itself, and that is frozen.

## Result
**Opened once on 2027-01-02, 08:53 UTC. H-V1 to H-V7 all passed** (`results/S6_real_pumps_2020.md`). Main list: 116 of 118 pumps found, chance 0.056; other lists 139 of 174.
H-V2 and H-V7 passed against a price rule that found exactly 0.000. That number is an effect of our own cut and says little about the rule; see below.

## After the opening (written 2027-01-02, after the result was known, before this check was run)
**Exploratory. It decides nothing, and no hypothesis, model, limit or wording above is changed by it.**
Price only was measured on the value that is cut at 20. At 0.2 false episodes it found nothing, most likely because quiet days reach the cut. `python -m c03 validate price-check` measures the same rule without the cut, on the same minutes and the same pumps, at the budgets of the rehearsal (2, 1, 0.5, 0.2, 0.1), beside the stored scores. Nothing is scored again.
The wording is fixed now, for each of the two groups of pumps, at 0.2:
- 95% interval of score minus the free rule above 0: *"the score is better than the size of the price move, also without our cut."*
- interval holds 0: *"against a price rule without our cut no difference is shown; the advantage of H-V2 (H-V7) comes from the cut."*
- interval below 0: *"a price rule without our cut finds more of these pumps than the score."*
The text about H-V2 and H-V7 always carries this sentence.

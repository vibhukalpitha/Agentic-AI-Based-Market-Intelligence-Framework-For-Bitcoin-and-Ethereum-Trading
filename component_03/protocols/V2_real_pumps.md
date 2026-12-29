# Protocol V2 and V3: real data (S6)
**Draft of 2026-12-29. The pumps from 2020 onward are closed and stay closed:** the author wants the weaknesses repaired first (`docs/REAL_DATA_PLAN.md`). No later pump was downloaded, counted or looked at. The text is made final before the opening. Settings: `configs/validation.yaml`.
`python -m c03 validate rehearse` runs the same measurement on the 52 pumps of July to December 2019. They are development data: weaknesses may be found and repaired there, nothing is proven.

## V2. Real pumps
**Events:** all Binance events from 1 January 2020 onward in the public list of [La Morgia et al.](https://github.com/SystemsLab-Sapienza/pump-and-dump-dataset) (messages of Telegram groups that announced a pump), at the version of the list that was fixed in S2. The pumps before July 2019 were used for training, those of July to December 2019 for choices. No model, limit or choice has seen a later one.
An event is left out only if Binance has no complete trade files for the coin on that day and the 7 days before. Those are listed.

**What is judged:** the released model version as it is (score SEQ4AG, detectors, ranks, fusion) and the released names of patterns. Nothing is trained, chosen or set with these pumps.

**How (the same as for the 2019 pumps, protocol M1, section 11):** every coin is scaled by its own past 7 days. Only minutes with trades are scored; earlier empty minutes count as usual. One limit per detector: at most 2 false episodes per coin-day over the 3 days before the events, all coins together.
Found = above the limit from 5 minutes before to 15 minutes after the announced time. Chance = the same window at the same time on the 3 days before. Intervals: bootstrap over coins.
The level of the live service (p-value against the coin's own scored week) needs two weeks of history and is not used here.

| ID | Statement | Pass |
|---|---|---|
| H-V1 | the Integrity Score reacts to real pumps | recall minus chance: 95% interval above 0 |
| H-V2 | it finds more of them than the size of the one-minute price move alone | difference: 95% interval above 0. The first plan asked for this. On the 2019 pumps that rule found 0.981, so this may well fail |
| H-V3 | it is not clearly worse than that rule | recall at least the recall of price only - 0.05 |
| H-V4 | models that saw **only planted events** find real pumps (round 1 of protocol M1, each of XGBoost and transformer) | recall minus chance: 95% interval above 0, for both |
| H-V5 | the names of real pumps are right | at least 80% of the shown names of found pumps are "Pump-and-dump-like" |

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
- the number of false alerts the live service would give on such coins, because the limit is set on these coins' own quiet days.

## Result
Not run yet.

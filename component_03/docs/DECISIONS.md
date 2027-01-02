# Decisions
| Date | Decision | Why |
|---|---|---|
| 2026-12-25 | Branch `Component03-new`; new project, nothing from earlier versions is used | author rule |
| 2026-12-25 | Colab and the 400 GB Drive both use the author's one Colab account, GPU included | author |
| 2026-12-25 | Database: SQLite, reached only through `store/repository.py` | author; Postgres later means one new adapter |
| 2026-12-25 | Displayed Integrity Score uses a log scale of the p-value, matched to the approved colour bands (40 and 70). Exact formula is fixed in the S4 protocol | `100 x p` is uniform on normal minutes, so about 40% of them would sit in the red band. States still come from the p-value itself |
| 2026-12-25 | Sapienza data is downloaded on Colab in S1 | author; laptop quota |
| 2026-12-25 | `verify` now fails on: no data, unfinished days at the edges, missing files, invalid trades, klines volume mismatch, lost minutes | the first version reported 0 problems for these cases, so the S1 gate could not be trusted |
| 2026-12-25 | Manifest is one file per symbol; temporary downloads use `--raw-dir` on the Colab disk | two machines can build BTC and ETH at once; deleted raw zips do not fill the Drive trash |
| 2026-12-25 | Table columns unchanged (`bar_store_v2`); timestamps pinned to nanoseconds | pandas 2 and 3 would otherwise write different types |
| 2026-12-25 | `python -m c03 test` next to `make test` | Windows has no `make` by default |
| 2026-12-25 | Rows repeated in full in a Binance file are counted once; rows that share only the id are kept and flagged | trade ids are unique. After dropping them, both affected ETH days equal the klines in every minute |
| 2026-12-25 | BTCUSDT 2021-12-24 keeps our bars; the two differing minutes are listed in `configs/data.yaml` | raw trades and aggTrades agree on 05:00:10.512, only the klines put these two trades in 04:59. The day totals are equal |
| 2026-12-25 | klines check is now exact for open, high, low, close | the first check allowed 0.001% on close (about 0.5 USD for BTC) and skipped open, high, low. All days are compared again with `recheck` |
| 2026-12-25 | Splits frozen as proposed in the report | must be fixed before a model sees data |
| 2026-12-25 | F1 size comes from 147 real Binance pumps, expressed as robust z-scores, not raw multiples | raw multiples of small coins (median 680 times the volume) are impossible on BTC |
| 2026-12-25 | F1 `weak` is half of the real 10% quantile; `medium` = 10%, `strong` = 50% | a test made only of huge events would be trivial (Wu and Keogh) |
| 2026-12-25 | F2 wash sizes are unrounded and small, not round | Cong et al. treat missing size clustering as the wash signature; the master report said "rounded" |
| 2026-12-25 | F3 to F6 sizes are DESIGN CHOICES, set once before any realism or model result; no minute above 60 times the usual activity | no real anchor exists |
| 2026-12-25 | Pump events are cut in three periods: calibration, realism, V2 hold-out (2020 onward) | V2 must stay unseen, so the code refuses to open it before S6 |
| 2026-12-25 | Normalisation uses exact past-7-day median and MAD, refreshed every hour | exact, causal and cheap enough for live use |
| 2026-12-25 | Every line of code that produces a result, Colab jobs included, is in this repo; file names say the stage and the task | author rule: any step can be opened and shown in the viva |
| 2026-12-25 | S-R1 repair round 1: F1 is learned from the real calibration pumps (A replays their trade pattern, B is a parametric model) | round 0 failed (AUC 1.0): our price rose too smoothly and without large trades |
| 2026-12-25 | Same-coin test H-SR1c added, H-SR1 kept and reported as failed | altcoins and BTC/ETH differ even without a pump (AUC 0.998), so H-SR1 measures the coin type |
| 2026-12-25 | No repair round 2 | both versions miss the limit narrowly (official: A 0.813, B 0.820); more tuning on the same 51 events would overfit the test |
| 2026-12-25 | The Colab run is the official one; every result file stores its library versions | scikit-learn 1.6 and 1.10 cut different grouped folds from the same seed, which moved B from 0.820 to 0.783 |
| 2026-12-25 | Three detectors of different kinds: autoencoder (normal data only), XGBoost, transformer; three seeds each | a family missed by one can be caught by another; seeds show how stable a result is |
| 2026-12-25 | Models are compared by event recall at 2 false episodes per symbol-day, no point adjustment | point adjustment lets random scores look good |
| 2026-12-25 | Rehearsal on the 52 real pumps of late 2019 right after S3 (protocol M1, section 11) | a weakness on real data shows early, while the 2020+ hold-out stays closed |
| 2026-12-25 | On altcoins, earlier minutes without trades count as usual (z = 0) | the median coin has a complete 10-minute window in only 2% of its minutes |
| 2026-12-25 | Official component name: AI-Based Market Integrity Intelligence Engine | chosen by the author; code names stay |
| 2026-12-25 | Order after M1 round 0: real-pump rehearsal, then one repair round, then out-of-fold scores | one round can answer both H-M4 and the rehearsal; out-of-fold models would have to be trained twice otherwise |
| 2026-12-26 | Repair round 1 of M1: 120 extra TRAIN days, and a comparison of training with and without the most volatile hours as normal examples | H-M4 failed, and a small check suggested that crash hours as normal examples hide real pumps (round 1 did not confirm this) |
| 2026-12-26 | The 52 pumps of late 2019 are development data from now on | they help to choose the arm of round 1; V2 uses only the pumps from 2020 onward |
| 2026-12-26 | S3 closed after repair round 1, arm `with_stress`; H-M2 (transformer), H-M3, H-M4 and H-M6 stay reported as failed | what is left is a question of fusion; more rounds on the same 52 pumps would overfit them |
| 2026-12-26 | The fused score is chosen among three simple candidates by a rule written before measuring (protocol S4) | both largest z and price only still beat every trained model on real pumps |
| 2026-12-26 | Repair round 2 of M1: real pumps of 2018 to mid 2019 join the training, with normal minutes of the same coins | published detectors learn from real pumps; in a small check both models went from missing many later pumps to finding 99% |
| 2026-12-26 | The claim "synthetic-only training works on real pumps" is tied to the round 1 models | round 2 models have seen real pumps |
| 2026-12-26 | Round 2 models kept (0.830 against 0.689 by the rule written before); S3 closed, third round unused | both models find all 52 pumps of late 2019; H-M2 (transformer) and H-M3 stay reported as failed |
| 2026-12-26 | S4 gets a candidate without the transformer (MEAN2) | its DEV recall fell in round 2; decided before any fused score was measured |
| 2026-12-26 | The fused score is computed on Colab, only the scored minutes go to the laptop | the feature files and bars would cost 1.4 GB of home internet |
| 2026-12-26 | Graphs of the score around eight known BTC/ETH events are added, days chosen before any score was seen | wanted by the author; easy to follow for the panel; illustration, not proof |
| 2026-12-26 | S4 baseline: MEAN3 chosen, H-S4 failed (1 of 6 unseen families) | recorded in protocol S4; the new design is compared with it |
| 2026-12-26 | A transformer stays in the system by design; finding unseen kinds is a main part of the research | the author's decision; results are always shown with and without it |
| 2026-12-26 | New transformer with two jobs (known patterns, unknown patterns), protocol M2; M1 models stay as they are | the old one learned six shapes and not what is normal; a small check found 0.71 of unseen events against 0.31 for XGBoost |
| 2026-12-26 | The name "Integrity Score" and an integrity monitor as such are not claimed as new | AIMM-X (2026) uses the same name |
| 2026-12-26 | `score dev` keeps finished parts on Drive, runs the sequence transformer once for both outputs and works without a GPU | a power cut and the GPU limit stopped the first run; no setting changed, checked on the small made-up market: same tables, choice and levels, scores equal within 0.000002 |
| 2026-12-26 | A small T-GNN returns, with the trade features as nodes instead of order-book levels; next to it a simple co-movement score (protocol M3) | both passed the rule written before the test, but the gain from the graph's edges did not come back in a repeat; the author asked for it; both go to a full training with and without edges, before TEST is opened |
| 2026-12-26 | The models are refreshed every month with recent normal minutes (protocol M4, to be tested on DEV) | the market changes: small models that found 0.71 beside their training days found 0.21 to 0.28 one to two years later, and 0.39 to 0.49 after a refresh |
| 2026-12-26 | Fake breakout becomes an extra family (F8) that is only used as an unseen test, never in training | the author's decision; shares parts with sweep and pump, which must be said beside the result; definition and rule are written before TEST is opened |
| 2026-12-26 | Spoofing and liquidity manipulation get their own order-book detector plan | the author sees them as main known patterns and the proposal names them; the trade models stay as they are |
| 2026-12-27 | Round 1 of S4: SEQ4 chosen, H-S4 passed in 4 of 6 families (the printed 5 counted a tie), H-S5 passed | recorded in protocol M2 and `results/S4_round1.md`; round 2 (M3, M4) follows before TEST |
| 2026-12-27 | A scan of four simple statistics becomes a second channel to be tested (protocol M5, scoring round 3, the last one on DEV) | the weak unseen families need other time scales; in the small check 0.28 to 0.42 without and 0.47 to 0.55 with the monthly refresh; the variants were picked on the same days, so DEV and TEST decide |
| 2026-12-27 | Order-book detector (protocol L2): 90 days of both coins, own split in time, patterns planted into real books | all days would be over 300 GB; the trial of one day passed its rules. The number of days was picked by Claude and can still be changed by the author |
| 2026-12-27 | The refresh training may run on Kaggle instead of Colab (`c03 move`) | Colab gives no GPU at the moment and forbids a second account to get around its limits; settings and seeds are the same, the data that goes there ends with CAL and holds no pump of 2020 or later |
| 2026-12-27 | Tardis order books (first day of every month since 2019, free) are kept as a possible second source for protocol L2 | read in its docs only, no file opened yet; would give about 31 days per coin inside TRAIN and 9 inside DEV of the trade models; research use is allowed, passing the data on is not |
| 2026-12-27 | Order-book detector: details fixed in protocol L2, section 4, after the days were built (178 of 180 coin-days are good) and before any planted event was scored | the comparison and the choice on TUNE must not depend on results; a fourth simple rule (emptied side) makes the hypotheses harder |
| 2026-12-27 | The order-book transformer reads two seconds per step | one step per second would take about 13 hours of training on two CPU cores; no GPU can be counted on |
| 2026-12-27 | Round 3 of S4 without refresh: SEQ4_S chosen, H-N1 passed, H-G1 and H-G2 failed | `results/S4_round3.md`; the final choice waits for the refreshed comparison of protocol M4 |
| 2026-12-27 | No simple rule inside the score; rules stay as baselines | the author's decision: the project has to show learned methods and data and AI engineering |
| 2026-12-27 | New protocol M6: learn a new kind from a few confirmed examples at the monthly refresh | the only learned idea of seven that helped in the small check besides the refresh; tested on DEV before it is used |
| 2026-12-27 | Impact is measured with means of 5 minutes and only on the disturbed side (protocol R1) | one minute of volume jumps by far more than 20% on quiet days; a planted recovery time comes back within 1 minute |
| 2026-12-27 | Explanations are exact Shapley values of three feature groups for the whole fused score (protocol E1) | 8 combinations only, so nothing has to be estimated; the truth of planted events is known, so the answers can be tested |
| 2026-12-27 | Similar moments are searched with the inner state of our own transformer, if it beats the description without learning on DEV (H-C1) | learned and tested, instead of a hand-made distance; time warping is too slow for five years of minutes |
| 2026-12-27 | Every model version is one folder that never changes; a new one goes live only after three checks, and one command goes back (protocol M7) | the live service, the explanations and the tests must use the same models |
| 2026-12-27 | Alerts confirmed as manipulation, or still unclear, are never learned as normal minutes | otherwise the monthly retraining would teach the models to overlook them |
| 2026-12-27 | API with FastAPI, database SQLite behind one file with all SQL | contract v1.0 is compared with a stored copy in every test run; Postgres later means changing one file |
| 2026-12-27 | Live trades are read in microseconds, lost trades are asked for again by their id | the Bar Store has microseconds since 2025 (share of equal trade times); without the repair one lost connection would leave 96 minutes without a score |
| 2026-12-27 | Round 3 of S4 with refresh: refresh adopted, SEQ4AG chosen; H-S4 (5 of 6) and H-G1 passed, H-G2 and H-N1 failed | `results/S4_round3_refreshed.md`; the T-GNN is part of the score, its edges show no gain, the scan is not used |
| 2026-12-27 | Protocol T1 fixes how TEST is opened: models of each month, F8 fake breakout as a family nobody was shown, refreshed against not refreshed | written before any TEST model or score exists; the models of 1 December 2026 become the live version |
| 2026-12-27 | Order-book detector: SEQ chosen on TUNE (0.908 shown, 0.383 left out); three checks before TEST | rules and scan near 0 needed an explanation, and O3 was not found when left out; protocol L2, section 5 |
| 2026-12-27 | The placebo check of the order-book detector failed (0.087 against 0.000 by chance); its TEST stays closed and repair round 1 is written before it runs (protocol L2, section 6) | a detector that finds events with almost nothing in them may have learned the planting and not the pattern |
| 2026-12-27 | The Integrity Score gets the same placebo check on DEV before TEST (protocol T1, section 5) | its models learned from planted events too; the rule is the one of L2, not a new one |
| 2026-12-27 | Arrays are copied before they are changed, and a replay follows the clock | the newest pandas gives read-only arrays; Windows does not wait in very short sleeps (GitHub run 18) |
| 2026-12-28 | Order-book repair round 1 stopped, round 2 written (protocol L2, section 7): planting no longer adds messages | the diagnosis showed that the detector recognised the extra message count, a mistake in our planting; earlier recall numbers for O1 and O2 are not used |
| 2026-12-28 | The placebo check of the Integrity Score passed on DEV (0.013 found, 0.013 by chance), so TEST opens in the same run | the rule was written before it ran (protocol T1, section 5) |
| 2026-12-28 | One improvement round for the order-book detector before its TEST (protocol L2, section 8) | round 2 passed the placebo check but finds only 7.9% of left-out patterns; the author finds that far too low, and TEST can be opened only once |
| 2026-12-28 | TEST of the Integrity Score opened once: 7 of 8 hypotheses passed, H-S7 (alerts per month) failed. Score, level and detectors stay as frozen | the rule of protocol T1: everything is reported and nothing is changed after opening; the monthly number of alerts is watched in the live service |
| 2026-12-28 | Impact and recovery measured (protocol R1): alerts are 1.3 to 1.55 times as strong as quiet moments and take 9 instead of 3 minutes. H-R2 (more evidence, larger impact) is not used as a finding | it failed on DEV and is 0.081 on TEST, although that passes the written rule |
| 2026-12-28 | BTC on 2024-08-05 stays WATCH; no setting is changed for it | near miss (p 0.0037, level 0.0034), explained in `results/S4_test.md`; tuning on one known day after TEST would be cheating |
| 2026-12-28 | Protocol E1 is measured on TEST with the models of each month, not with the released version; written before its first real run | the released version has seen normal minutes of the TEST months |
| 2026-12-28 | User interface (S9): exactly two main tabs that hold everything a user needs; no model names, model shares or other backend details anywhere; similar moments are shown as in `similar_context_mockup` | author: such details are of no use to a normal user, and the author explains them to the panel in person |
| 2026-12-28 | An alert also gets the name of the closest known pattern, or "No clear match" (protocol N1, route `/pattern`, contract 1.1). It comes after the alert; score, levels and states stay frozen | wanted by the author; a small classifier on the trade features, because the library of similar moments holds real moments without a family and its space changes every month |
| 2026-12-28 | "Liquidity stress", spoofing and layering are not named from trades; "Liquidity-sweep-like" is | they are defined by the order book, and at our alerts spread and depth were not visibly disturbed (H-R4); they follow after the order-book TEST |
| 2026-12-29 | Arm `mixed` replaces the order-book detector of round 2 and goes to TEST (protocol L2, section 8) | mean 0.465 against 0.365 for `base` on TUNE, placebo check passed; left-out O1 and O3 are still hardly found and this is said openly |
| 2026-12-29 | Protocol E1 passed on TEST: explanations, evidence level and learned similar moments are used as built. No percentage of the evidence level is shown to users | all six hypotheses passed on DEV and TEST; the shares come from days full of planted events, so only their order counts |
| 2026-12-29 | Names of patterns are released (protocol N1), worded "Closest known pattern: ...-like" with "Closest of six known patterns. The real cause can be different."; no counts of names anywhere | 95% of the names are right on TEST, but H-N3 failed: 75% of the alerts of a pattern it never saw get a wrong name |
| 2026-12-29 | The real pumps from 2020 onward stay closed until known weaknesses are repaired on the pumps of 2019; more real sources are added (`docs/REAL_DATA_PLAN.md`) | the author wants a good validation on real data without hurry; the hold-out can be opened only once |
| 2026-12-29 | Order-book TEST opened once: 0.840 found, H-O1 to H-O3 passed. The detector is final and is shown apart from the Integrity Score | protocol L2; the score is frozen and the order book exists only for some days of the past |
| 2026-12-29 | Spoofing-, layering- and liquidity-stress-like names are not shown yet | the detector does not say which of the three it is, and the service has no live order book yet; steps in protocol L2 |
| 2026-12-29 | Repair round 1 on the pumps of 2019: smaller budgets of false alerts, why two detectors find nothing, the ALERT level of the product. The score itself is not changed; one limit per coin is dropped | first rehearsal (`results/S6_rehearsal_2019.md`); the rules in protocol V2 were written before the run and choose by the price rule and by the share of answers, never by our recall |
| 2026-12-29 | Real pumps: H-V2 is asked at 0.2 false episodes per coin-day and H-V6 (ALERT level of the product, 10% of the week with trades) is added; no second repair round | the rules written before the second rehearsal gave these values (`results/S6_level_2019.md`); what is left lies in the frozen score |
| 2026-12-29 | Alerts per month are studied on DEV and CAL only (protocol H7); the released score and level stay | TEST is used; proof can only come from December 2026 and later |
| 2026-12-30 | Protocol H7: no way to steady the alerts per month passed its rule; the released 7 days and fixed level stay, H-S7 stays failed | the adaptive level brings all months into the band but has 2.23 episodes per day (limit 2); longer references are worse |
| 2026-12-30 | The later pumps come from three public lists, each pump once. A new list is used only if the price rule finds 80% of its pumps of late 2019 | more real pumps give a clearer answer; the rule looks at the list, not at our score |
| 2026-12-30 | Both new lists missed that rule. The verdict on real pumps is made on the Sapienza list alone; pumps that only the new lists hold are judged apart as H-V7. Protocol V2 is final | the rule was written first and is kept; taking the lists in because our score does well on them would choose the test in our favour |
| 2027-01-02 | Version 2 of the ALERT level and of the names before the real pumps are opened (author). Chosen on DEV and CAL, tested once on December 2026; H-S7 and H-N3 stay reported as failed | the author wants the two failed parts repaired; TEST is used, December was never scored (protocol N2) |
| 2027-01-02 | Version 2 of the names must keep at least 80% of the alerts on known patterns named and right; the first proposal was 60% | the author counts a lost name on a known pattern as a loss; written before any result was seen |
| 2027-01-02 | The stricter adaptive level failed on DEV (0.569 of the planted events instead of 0.850). One last round with a floor under the level | after a long event the level falls to zero and the system is blind for hours (protocol N2, section 6) |
| 2027-01-02 | The ALERT level of version 1 stays for good. The level with a floor also failed on DEV (0.700 instead of 0.850); H-S7 is reported as a known weakness and H-L1 is dropped | fewer alerts would cost more found events than the plan allows (protocol N2, round 2) |
| 2027-01-02 | Names of version 2: the 85% row (version 1 plus the distance check), not the row of the written rule (author) | 89% instead of 83% of the known alerts named and right, for 62% instead of 65% of the unknown ones refused; decided before December was opened |
| 2027-01-02 | Version 1 of the names stays: version 2 failed H-N5 in December (34% instead of 50%). Protocol V2 is frozen with version 1 of both parts | rule of protocol N2, section 4; the new patterns were found (0.912 against 0.069 of the best simple rule), only their names are weak |
| 2027-01-02 | Evidence on real BTC for the viva (author): the false SEC post, three more false news with documented minutes, and official news as a counter-test (protocol B1). Models are trained again with data before each day only | no public list of proven BTC manipulation exists; the SEC case is the only one with a conviction, and that is for the hack |
| 2027-01-02 | The real pumps were opened once: H-V1 to H-V7 passed. The price rule is measured again without our cut of 20, as a check that decides nothing | price only found exactly 0 pumps at 0.2 false episodes, most likely an effect of our own cut; quoting that number without the check would mislead |
| 2027-01-02 | The training of protocol B1 may run on Kaggle (author); the cases are measured on Drive afterwards | same code, settings and seeds; the packed data ends with DEV and holds no score of the cases and no pump of July 2019 or later. Models made on another graphics card can differ in the last digits |

## Open
| Question | Needed by |
|---|---|
| Exact PP2 date | now (sets the freeze date) |
| Deploy host; who builds the shared frontend | S8-S9 |
| Do other components already use C03 routes? | S8 |

## Known weaknesses and what is done about them (2026-12-26)
| Weakness | What we do | Stage | What stays open |
|---|---|---|---|
| Unseen kinds of manipulation | H-S4 measures the fused score on families nobody was shown. If it fails: more varied training patterns would need S3 opened again (author decides) | S4 | no detector can promise to find every new kind |
| No proven labels on BTC/ETH | one court-documented case inside our data: the false SEC post of 2024-01-09 (US Department of Justice, sentence of May 2025); seven more known events as graphs; real pumps from 2020 onward on small coins | S4, S6 | one case gives no recall number |
| False alerts | level set on CAL, WATCH and ALERT, uncertainty; table of how many alerts would be right if manipulation is rare | S4, S5 | the true rate of manipulation is unknown |
| Unstable transformer | MEAN2 can leave it out; ablation without each detector and each feature group | S4, S5 | |
| No order book | CryptoHFTData from 2025-06-28: spread, depth and order-book activity as evidence and for impact and recovery. A spoofing check only if time allows | after S4 | starts after TRAIN and DEV, so it cannot train the main models; no labelled spoofing found |
| Drift | adaptive level compared on CAL, alert share of every month (H-S7), later the same check on live data | S4, S8 | a real change of the market needs new training |
| Training by hand | one command trains, checks and releases a new version (`c03 retrain`), one goes back (`c03 versions rollback`) | S8, code done 2026-12-27 | the start stays manual; first real run after the score is final |

CryptoHFTData as read on 2026-12-26 (web pages; no file downloaded yet): Binance spot order books from 2025-06-28, hourly Parquet; 60 files per minute without an account, no limit with a free one.
Terms: personal and internal use, no redistribution of the data, own results may be published as long as the data cannot be rebuilt from them. University use is not named. Known gaps: 4-5, 9-10 April and 22 September 2026.
Tardis: the first day of every month is free without a key (cross-check).

## Working timeline (proposal; replaces report 14.4 because about 80% is wanted by 1 January)
| Date | Stages |
|---|---|
| 25-26 Dec | S0; Colab Bar Store run starts; S2 code on the days already on the laptop |
| 27-28 Dec | S1 closed (`verify` clean, splits frozen); S2 injected days and features |
| 29 Dec | S3 training on Colab GPU |
| 30 Dec | S4 Integrity Score |
| 31 Dec | S5 evidence, S6 real-label checks |
| 1 Jan | S7 impact and recovery |
| after 1 Jan | S8, S9, and the order-book (L2) part |
Never cut: tests, protocols, V0, V2, viva map. Order-book part (spoofing, liquidity): plan with the author on 27 Dec; not cut without asking.

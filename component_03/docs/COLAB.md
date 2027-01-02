# Colab: big downloads and model training only

Each job is one plain Python file in `colab/`. Open a notebook with the author's Colab account, paste the whole file
into one cell and run it. Every file can be run again after a disconnect; finished work is skipped.

| File | Job | Runtime |
|---|---|---|
| `colab/s1_build_barstore.py` | download raw trades, build all days (BTC then ETH) | CPU |
| `colab/s1_finish_barstore.py` | repair days with repeated rows, exact klines check, make `bars_1m.zip` | CPU |
| `colab/s2_build_injected.py` | add synthetic events to 140 days, build real pump events, protocol S-R1, make `injected.zip` | CPU |
| `colab/s3_build_features.py` | normalised features of all minutes and of the injected days | CPU |
| `colab/s3_build_extra_days.py` | 120 extra TRAIN days with synthetic events and their features (M1 repair round 1) | CPU |
| `colab/s3_train_models.py` | protocol M1: train and compare the detectors, rehearsal on real pumps, out-of-fold scores, make `models_m1.zip` | GPU (T4) |
| `colab/s4_out_of_fold.py` | only the out-of-fold scores of M1, if they have to be made again | GPU (T4) |
| `colab/s4_fuse_scores.py` | protocol M2: train the detectors for unseen kinds; choose and freeze the fused score on DEV, levels on CAL, make `score_s4.zip`; TEST stays closed | GPU (T4) for the training; the rest also runs without a GPU, slower |
| `colab/s4_refresh.py` | protocols M3, M4 and M5: train the co-movement score and the graph network with and without edges, refresh all models month by month, choose the fused score with and without the refresh and the scan, make `score_s4.zip`; TEST stays closed | GPU (T4) |
| `colab/kaggle_bridge.py` | `JOB = "realbtc"` (set now): sends the training of protocol B1 and, when it is back, measures the cases on Drive, once. Sends work to a private Kaggle dataset and takes the results back to Drive; run it before and after the notebook. `JOB = "test"`: sends protocol T1 (F8 days and placebo days); `JOB = "refresh"`: the work of `s4_refresh.py`; `JOB = "orderbook"`: the work of `l2_arms.py`, without the order-book TEST days | CPU |
| `colab/kaggle_refresh.py` | the Kaggle notebook. `JOB = "realbtc"` (set now): trains the models of protocol B1, scores nothing; `JOB = "test"`: trains the models of the TEST months and opens TEST once; `JOB = "refresh"`: the work of `s4_refresh.py`; `JOB = "orderbook"`: the work of `l2_arms.py`. Every 20 minutes the finished models go to a private dataset, and a new session goes on from there | Kaggle, GPU T4 x2 |
| `colab/l2_check.py` | download 8 single hours of order books and print size, gaps and detail; nothing is stored | CPU |
| `colab/l2_trial.py` | one day: is the rebuilt book right, and how long does a day take; nothing is stored | CPU |
| `colab/l2_build_days.py` | protocol L2: rebuild 90 days of BTC and ETH order books, one row per second, 2 to 3 GB on Drive | CPU |
| `colab/l2_train_detector.py` | protocol L2: train the order-book detectors, compare them on TUNE and freeze one, make `orderbook_l2.zip`; TEST stays closed | CPU (about 7 hours) or GPU |
| `colab/l2_check_detector.py` | protocol L2, section 5: are the rules treated fairly, is a planted nothing found, does a second channel help; TEST stays closed | CPU |
| `colab/l2_repair.py` | protocol L2, section 7: the detector without the trace of the planting: train, compare on TUNE, check again, make `orderbook_l2_repair2.zip`; TEST stays closed | CPU (about 5 to 7 hours, goes on after a disconnect) or GPU |
| `colab/l2_arms.py` | protocol L2, section 8: train larger transformers, compare them on TUNE with three seeds for every left-out pattern, keep one; TEST stays closed | GPU |
| `colab/l2_open_test.py` | protocol L2: checks that arm `mixed` is the kept detector, then opens the order-book TEST once | CPU (about 2 to 3 hours) or GPU |
| `colab/s7_impact.py` | protocol R1: impact and recovery of the alerts on DEV and TEST, spread and depth on the order-book days, the pictures | CPU |
| `colab/s5_evidence.py` | protocol E1: are the explanations right, do more checks mean more right alerts, are the similar moments really similar; DEV, then TEST once | CPU |
| `colab/s5_pattern_name.py` | protocol N1: trains the small classifier that names the closest known pattern of an alert, DEV, then TEST once | CPU |
| `colab/s6_rehearse.py` | rehearsal of the real-data validation on the 52 pumps of 2019; the later pumps stay closed | CPU |
| `colab/s6_level.py` | second rehearsal on the pumps of 2019: fewer false alerts, the ALERT level of the product, detectors that find nothing | CPU |
| `colab/s4_monthly.py` | why some months get too many alerts, other references on DEV and CAL (protocol H7) | CPU, a few minutes |
| `colab/s6_lists.py` | are two more lists of pumps good enough? 46 pumps of late 2019 that nothing was trained on; the later pumps stay closed | CPU, about an hour |
| `colab/s6_open.py` | opens the real pumps from 2020 onward, **once** (protocol V2). Only when the author says so | CPU, can go on after a stop |
| `colab/s6_price_check.py` | after `s6_open.py`: the price rule without its cut, from the stored scores (protocol V2, "After the opening"); decides nothing | CPU, some minutes |
| `colab/s6_real_btc.py` | four documented false news on BTC and the minutes of official news: trains the score without the future, then measures once (protocol B1) | GPU (T4), a few hours, can go on after a stop |
| `colab/s8_version2.py` | version 2 of the ALERT level and of the names, chosen on DEV and CAL (protocol N2) | CPU, about an hour |
| `colab/s8_round2.py` | last round of version 2 on DEV and CAL: ALERT level with a floor, names with the limit of 80% | CPU, about 10 to 20 minutes |
| `colab/s8_december.py` | the one test on December 2026: downloads the month, plants two new and six known patterns, scores once (protocol N2, section 4). Only after the author has chosen the names | CPU, about 2 hours, may be stopped |
| `colab/draw_figures.py` | draws the stored results as pictures into `figures/` in Drive and shows them; results that are not ready are listed as "later" | CPU |

The code itself comes from GitHub, so push before running a cell. Data goes to `MyDrive/integritysense_data`.
The laptop downloads only `bars_1m.zip`, `injected.zip` and `models_m1.zip` and `score_s4.zip`, never `bars_1s`.

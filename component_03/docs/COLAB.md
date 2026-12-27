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
| `colab/kaggle_bridge.py` | when Colab gives no GPU: sends the work of `s4_refresh.py` to a private Kaggle dataset and takes the results back to Drive; run it before and after the notebook | CPU |
| `colab/kaggle_refresh.py` | the work of `s4_refresh.py` as a Kaggle notebook; stops itself after 11 hours and keeps what is finished | Kaggle, GPU T4 x2 |
| `colab/l2_check.py` | download 8 single hours of order books and print size, gaps and detail; nothing is stored | CPU |
| `colab/l2_trial.py` | one day: is the rebuilt book right, and how long does a day take; nothing is stored | CPU |
| `colab/l2_build_days.py` | protocol L2: rebuild 90 days of BTC and ETH order books, one row per second, 2 to 3 GB on Drive | CPU |
| `colab/l2_train_detector.py` | protocol L2: train the order-book detectors, compare them on TUNE and freeze one, make `orderbook_l2.zip`; TEST stays closed | CPU (3 to 5 hours, a guess) or GPU |

The code itself comes from GitHub, so push before running a cell. Data goes to `MyDrive/integritysense_data`.
The laptop downloads only `bars_1m.zip`, `injected.zip` and `models_m1.zip` and `score_s4.zip`, never `bars_1s`.

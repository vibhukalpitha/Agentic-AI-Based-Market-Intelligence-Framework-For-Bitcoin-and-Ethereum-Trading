# Related work used for the design (read 2026-12-26)
Reported numbers belong to the papers' own data and metrics. They are not comparable with ours.

| Paper | What it did, on what data | What we take |
|---|---|---|
| La Morgia et al., [The Doge of Wall Street](https://arxiv.org/abs/2105.00733) | Random Forest and AdaBoost on trade chunks around 317 confirmed Binance pumps, 5-fold cross-validation. Main signal: rush orders (buys filled in the same millisecond). Reported F1 94.5% with 25-second chunks | Train on real pumps, with ordinary trading of the same coins as normal class (M1 round 2) |
| Chadalapaka et al., [Crypto Pump and Dump Detection via Deep Learning Techniques](https://arxiv.org/abs/2205.04646) | C-LSTM and Anomaly Transformer trained with labels on 343 real Binance pumps. Reported F1 up to 93.6% (15-second chunks) | A transformer can find pumps when it is trained on real ones |
| Ruff et al., [Deep Semi-Supervised Anomaly Detection](https://arxiv.org/abs/1906.02694) | Image and classic outlier data. Explains why a classifier is weak on new kinds of anomalies, while methods built around the normal class are not | Explains our H-M3 result; reason to keep the autoencoder in the fused score |
| Zhao and Hryniewicki, [XGBOD](https://arxiv.org/abs/1912.00290) | Scores of unsupervised detectors as extra inputs of XGBoost, 7 outlier datasets; better on 6 of 7 | Tried in the small check: no gain on real pumps, not used |
| Carmona et al., [Neural Contextual Anomaly Detection](https://arxiv.org/abs/2107.07702) | Trains on injected anomalies plus mixing of windows; injections that resemble the real anomaly helped most | Supports the same step: training events should look like real ones. Window mixing is an open idea for unseen families |
| Cong et al., [Crypto Wash Trading](https://arxiv.org/abs/2108.10984) | 448 million trades on 29 exchanges, July to November 2019. Tests whole exchanges and pairs, not single minutes | Signature of family F2; no per-minute wash labels exist, so F2 stays synthetic |
| Bolz et al., [Machine Learning-Based Detection of Pump-and-Dump Schemes in Real-Time](https://arxiv.org/abs/2412.18848) | Ranks 51 coins shortly before 43 pumps on Poloniex with z-scores against the coin's own past days | Same idea of scaling each coin by its own past |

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

## Finding kinds of anomalies that were never shown (read 2026-12-26; the first three as abstracts only)
| Paper | What it did, on what data | What we take |
|---|---|---|
| Ding et al. 2022, [Catching Both Gray and Black Swans](https://arxiv.org/abs/2203.14506) | Image data. Separate parts of one model for anomalies that were shown, for pseudo anomalies made from normal data, and for unusual residuals | One transformer with separate outputs for known and unknown patterns |
| Xu et al., [Calibrated One-class Classification for Time Series (COUTA)](https://arxiv.org/abs/2207.12201) | Ten real time-series datasets. Normal windows are disturbed on purpose and the model learns to tell them apart | Generic disturbances of normal market minutes as training examples |
| [CutAddPaste](https://doi.org/10.1145/3637528.3671739), KDD 2024 | Standard time-series benchmarks. Patches are cut from random places, a trend is added, and they are pasted elsewhere | The same kind of disturbance |
| Lan et al., [Time-RCD](https://arxiv.org/abs/2509.21190), ICML 2026 | Plain transformer trained only on synthetic anomalies with a label for every token, tested on datasets it never saw. Argues that reconstruction smooths small anomalies away | The closest published design to ours: long context, a label for every minute, no real labels needed |
| [IMPACT](https://arxiv.org/abs/2603.29183) | Open-set time-series detection: some kinds are labelled, others appear only in the test. A separate output for unseen kinds | Same question as our leave-one-family-out test. Unseen kinds stay clearly harder there too (AUC 0.62 to 0.75) |
| [GenIAS](https://arxiv.org/abs/2502.08262) | A learned generator of anomalies does better than fixed disturbances on nine datasets | Possible next step; not used, more parts to train and explain |
| Liu and Paparrizos, [The Elephant in the Room (TSB-AD)](https://neurips.cc/virtual/2024/poster/97690), NeurIPS 2024 | 40 methods on 1,070 series. Simple methods and small networks often beat transformers | A transformer needs proof: we train XGBoost on the same disturbances and always report simple rules |
| Sarfraz et al., [Quo Vadis](https://arxiv.org/abs/2405.02678) | Random scores look excellent under point-adjusted F1; simple baselines match deep models | We count events at a fixed number of false alerts, without point adjustment |
| Zhao et al., [DCSO](https://arxiv.org/abs/1911.10418) | Combining outlier scores: the average is stable but can lose the good detector, the maximum keeps it but is less stable | Explains why the S4 average lost F1 and F4 when unseen; both rules are compared |
| Hansen et al., [Periodicity in Cryptocurrency Volatility and Liquidity](https://arxiv.org/abs/2109.12142) | BTC and ETH on Binance: clear patterns by hour, weekday and within the hour (first minute, every 5 and 15 minutes) | Time of day as model input: "too busy for this hour" needs it |
| [Multilevel manipulation from the order book](https://arxiv.org/abs/2508.17086) | Transformer encoder on order books of three stocks; spoofing is injected, because labelled cases are rare | Supports injected events; it reports no test on unseen kinds |

## Similar systems (read 2026-12-26; a short search, not a complete survey)
| System | What it is | Difference to C03 |
|---|---|---|
| Neela 2026, [AIMM-X](https://arxiv.org/abs/2601.15304) | Explainable market integrity monitoring from price and volume plus public attention, **also with an "Integrity Score"** made of additive parts. The abstract says it screens windows for review and reports no detection rate | C03 learns from trades per minute, measures recall at a fixed number of false alerts and tests unseen kinds. The name "Integrity Score" is not new and must not be claimed as such |
| [Study of BTC, ETH and XRP trades](https://arxiv.org/abs/2607.13916), April to June 2025 | Complexity measures of trades on four exchanges; finds unusual transaction counts on Bitget after mid-May 2025, possibly artificial, without direct proof | A diagnosis of whole periods and exchanges, not an alert per minute |
| [Kaiko Market Surveyor](https://www.kaiko.com/products/monitoring/market-surveyor) | Commercial surveillance of trades and order books across venues: spoofing, layering, wash trading, front-running | Sold to exchanges, banks and brokers; methods and error rates are not on the page |
| [Eventus Validus](https://www.eventus.com/digital-asset-venues/) | Commercial trade surveillance for exchanges and brokers, uses account data | Needs account identities, which public data does not have |

We found no system with all parts of C03, but the search was short: write "we did not find", never "first".

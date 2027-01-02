# Plan for the validation on real data (2026-12-29)
Wanted by the PP1 panel. The author wants it done well and the weaknesses repaired first. The pumps from 2020 onward stayed closed until step 5.

## Weaknesses that matter on real data
| # | Weakness | Can it be repaired honestly? |
|---|---|---|
| 1 | The names of patterns were never tried on a real pump | Done: all 40 shown names were right, 12 of 52 "no clear match" (`results/S6_rehearsal_2019.md`). No repair |
| 2 | False alerts on thin coins raise the common limit (found in M1) | Tried: one limit per coin finds fewer pumps (0.942 against 1.000). Dropped |
| 3 | The pumps are judged with a limit made for the test, not with the ALERT level of the product (p-value against the coin's own week) | Done: ALERT at 47 of 52 pumps, 0.47 false episodes per quiet day (`results/S6_level_2019.md`); joins the judgement as H-V6 |
| 3a | At 2 false episodes per day the price rule finds 0.981, so the comparison says nothing | Done: H-V2 is asked at 0.2 false episodes per day |
| 3b | Two of the six detectors of the score find no pump at all | They call almost every minute of a small coin unusual; made for BTC and ETH only. Not repaired, the score is frozen; said openly |
| 4 | Too many alerts in 9 of 28 months (H-S7) | First study: nothing better (`protocols/H7_alerts_per_month.md`). Version 2, a stricter adaptive level, is tried in protocol N2 |
| 5 | Unknown patterns get a wrong name (H-N3) | F8 is used up. Version 2 is tested with two new patterns on December 2026 (protocol N2) |
| 6 | Unshown spoofing and liquidity pulls are hardly found | No: protocol L2 allows no further round. Said openly |
| 7 | No real labelled wash trades, rush bursts, sweeps, drift for BTC or ETH | No public data known. Partly helped by the cases below |

The Integrity Score already finds all 52 pumps of 2019, so recall cannot be improved there; 1 to 3 are about names, false alerts and the level.

## More real events
| Source | What | Use |
|---|---|---|
| [La Morgia et al.](https://github.com/SystemsLab-Sapienza/pump-and-dump-dataset) | Binance pumps with announced time | main hold-out, 2020 onward |
| [Hu et al.](https://github.com/Bayi-Hu/Pump-and-Dump-Detection-on-Cryptocurrency) | 709 pumps, 2019 to January 2022, 445 of them on Binance | later pumps join the hold-out; the same pump in two lists counts once |
| [PumpSense](https://arxiv.org/abs/2605.09431) | 2,246 announcements, 2017 to April 2023, several exchanges | the same; adds 2022 and 2023, if times and coins fit our data |
| [False SEC post, 9 January 2024](https://www.justice.gov/opa/pr/alabama-man-sentenced-14-months-connection-securities-and-exchange-commission-x-hack-spiked) | hacked account, false news about Bitcoin, one man sentenced | the only case on **BTC** with a conviction found so far; it is for the hack, not for market manipulation. The day lies in TRAIN, so it needs models without that day. One case, an illustration |
| Binance about [MOVE](https://finance.yahoo.com/news/binance-offboards-market-maker-said-100720331.html) and [GPS, SHELL](https://www.binance.com/en/support/announcement/4a5fa79a6c174db29c43122db732af1e) | market makers removed for misconduct, 2024 and 2025 | case studies only: no exact minutes, and the coins were just listed, so the 7 days of history the score needs are missing or short |
| Official news minutes (US inflation, interest rates) | real strong moves of BTC and ETH that are **not** manipulation | counter-test: how often does the system alert there? |

## Steps
1. Rehearsal on the 52 pumps of 2019: names, false alerts, limits (`colab/s6_rehearse.py`, CPU). **Done 2026-12-29.**
2. Repair 3, 3a and 3b on those pumps. At most two rounds, each written down before it runs. **Round 1 done 2026-12-29** (`protocols/V2_real_pumps.md`); no second round is planned.
3. Alerts per month: **done 2026-12-30, nothing is changed** (`protocols/H7_alerts_per_month.md`). The change of models is not the reason; the excess sits on a few days.
4. Event lists and protocol V2: **done 2026-12-30, the protocol is final.** On 45 pumps of 2019 that nobody had used the score finds 0.911, price only 0.600 (`results/S6_lists_2019.md`). The two new lists missed their rule and are judged apart.
4b. Version 2 of the ALERT level and of the names, asked for by the author on 2027-01-02: chosen on DEV and CAL (`colab/s8_version2.py`), then tested once on December 2026 (`protocols/N2_version2.md`). The level failed twice on DEV, version 1 stays. The names go on to December (`colab/s8_december.py`). **Done 2027-01-02:** the new patterns are found (0.912), the names of version 2 failed, version 1 stays in both parts (`results/S8_december_2026.md`).
5. The author opens the hold-out once. **Done 2027-01-02:** all seven hypotheses passed, 116 of 118 and 139 of 174 pumps found (`results/S6_real_pumps_2020.md`). Open: the price rule without our cut (`colab/s6_price_check.py`, decides nothing).
6. BTC and ETH: the SEC case, three more documented false news and 47 official news moments (`protocols/B1_real_btc.md`, `colab/s6_real_btc.py`). Rules written 2027-01-02 before any score was seen; not run yet.

## What even a perfect result will not show
Pumps are on small coins. That manipulation of BTC or ETH is found in general cannot be shown with public data; for them there is one proven case and planted events.

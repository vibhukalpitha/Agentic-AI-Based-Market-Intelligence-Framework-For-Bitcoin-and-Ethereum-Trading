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

## Open
| Question | Needed by |
|---|---|
| Exact PP2 date | now (sets the freeze date) |
| Deploy host; who builds the shared frontend | S8-S9 |
| Do other components already use C03 routes? | S8 |
| CryptoHFTData terms | S1 |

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
Never cut: tests, protocols, V0, V2, viva map. First to go: F7 spoofing, then the L2 model variant.

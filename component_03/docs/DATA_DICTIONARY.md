# Bar Store v2 - column dictionary (C03 / IntegritySense)

Built by `src/c03/data/barstore.py` from Binance Vision spot **raw trades** (BTCUSDT, ETHUSDT; UTC; 2021-11-01 onward).
Two tables per symbol-day: `bars_1m` (1440 rows, every minute) and `bars_1s` (only seconds that had trades).
Verified against Binance's own 1m klines for every day (trade count, close, volume).

## bars_1m (49 columns)
| group | columns | meaning |
|---|---|---|
| time | ts_utc, has_trades | minute start (UTC); False if no trade in that minute (counts 0, prices NaN) |
| price | open, high, low, close, vwap | trade prices in the minute; vwap = quote_volume / volume |
| volume | volume, quote_volume, taker_buy_base, signed_volume | base volume; USDT volume; volume where the taker was the buyer; buy minus sell volume |
| counts | n_trades, n_buy_trades, n_sell_trades | raw fills (individual trades, not aggTrades) |
| trade size | q_p50, q_p90, q_p99, q_max | quantiles of trade size inside the minute |
| large trades | lg1_n, lg2_n, lg3_n | number of fills with qty >= tier (BTC 0.1/0.5/1.0, ETH 2/10/20). lg1 = primary large-trade definition |
|  | lg1_vol, lg1_buy_vol | volume and taker-buy volume of tier-1 large trades |
| size buckets | vol_mid, buy_vol_mid, vol_small, buy_vol_small | volume and buy volume of mid (0.1x..1x tier 1) and small (<0.1x tier 1) trades |
| price path | rv_trade, n_price_changes | sum of squared log price changes between consecutive trades; how many trades changed price |
|  | rv_1s, max_abs_ret_1s | same from 1-second closes (less noisy); largest 1-second move |
| rush orders | n_active_sec, max_trades_per_sec, std_trades_per_sec, top_sec_share | seconds with trades; busiest second; std of per-second counts (60 s); share of the minute's trades in the busiest second |
| spacing | gap_min_us, gap_med_us, gap_max_us, zero_gap_share | time between consecutive trades (microseconds; ms data are x1000) and share of gaps equal to 0 |
| patterns | n_side_switches, max_buy_run, max_sell_run | changes of taker side; longest run of consecutive taker-buys / taker-sells |
|  | n_unique_qty, max_same_qty_count, same_qty_share | distinct trade sizes; most repeated size; 1 - unique/n_trades |
| quality | qc_missing_ids, qc_dup_ids, qc_time_back, qc_flag | trade-id gaps, duplicate ids, time going backwards in that minute, counted after fully identical repeated rows are dropped; qc_flag = any of them |

## bars_1s (sparse, one row per second with trades)
ts_utc, open, high, low, close, volume, buy_volume, n_trades, n_large (tier 1), q_max.
Insurance table: new minute/window aggregates can be built from it later without re-downloading raw data.

## Notes
- Timestamps: ms until 2024-12-31, microseconds from 2025-01-01; both normalised (report keeps the original unit).
- L2 (spread, depth, order-book activity) is a separate table (CryptoHFTData, from 2025-06-28).
- Raw trades are deleted after each day; only these two tables are kept (about 0.15 MB + 1-2 MB per symbol-day).
- Rows of a Binance file that are identical in every field (same trade id, price, size, time, side) are one trade and are counted once.
  Found on two days: ETHUSDT 2026-04-29 (34,000 rows) and 2026-07-24 (259,000 rows).
- Known klines difference: BTCUSDT 2021-12-24, 04:59 and 05:00 (see `configs/data.yaml`).
- 2023-03-24: 152 minutes without trades on both symbols, in the raw trades and in the klines.

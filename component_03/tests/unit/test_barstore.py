"""Bar Store v2 against a slow, obvious reference: one minute at a time, no shared code."""
import re

import numpy as np
import pandas as pd
import pytest

from c03.common.paths import COMPONENT_ROOT
from c03.data import barstore
from conftest import DATE, DAY0_MS, make_trades


def runs(flags, side):
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f == side else 0
        best = max(best, cur)
    return best


def slow_minute(g, tiers):
    p, q, buy = g.price.tolist(), g.qty.tolist(), [not b for b in g.is_buyer_maker]
    us = [t * 1000 for t in g.time]
    n = len(p)
    gaps = [b - a for a, b in zip(us, us[1:])]
    per_sec, close_sec = {}, {}
    for t, price in zip(us, p):
        s = t // 1_000_000
        per_sec[s] = per_sec.get(s, 0) + 1
        close_sec[s] = price
    sec_close = [close_sec[s] for s in sorted(close_sec)]
    r1 = [np.log(b / a) for a, b in zip(sec_close, sec_close[1:])]
    counts = list(per_sec.values()) + [0] * (60 - len(per_sec))
    same = {}
    for x in q:
        same[x] = same.get(x, 0) + 1

    def vol(cond, only_buy=False):
        return sum(x for x, b in zip(q, buy) if cond(x) and (b or not only_buy))

    t1 = tiers[0]
    big, mid, small = (lambda x: x >= t1), (lambda x: 0.1 * t1 <= x < t1), (lambda x: x < 0.1 * t1)
    bought = vol(lambda x: True, True)
    return {
        "has_trades": True, "open": p[0], "high": max(p), "low": min(p), "close": p[-1],
        "volume": sum(q), "quote_volume": sum(g.quote_qty), "vwap": sum(g.quote_qty) / sum(q),
        "taker_buy_base": bought, "signed_volume": bought - (sum(q) - bought),
        "n_trades": n, "n_buy_trades": sum(buy), "n_sell_trades": n - sum(buy),
        "q_p50": np.quantile(q, 0.5), "q_p90": np.quantile(q, 0.9), "q_p99": np.quantile(q, 0.99), "q_max": max(q),
        "lg1_n": sum(x >= tiers[0] for x in q), "lg2_n": sum(x >= tiers[1] for x in q), "lg3_n": sum(x >= tiers[2] for x in q),
        "lg1_vol": vol(big), "lg1_buy_vol": vol(big, True), "vol_mid": vol(mid), "buy_vol_mid": vol(mid, True),
        "vol_small": vol(small), "buy_vol_small": vol(small, True),
        "rv_trade": sum(np.log(b / a) ** 2 for a, b in zip(p, p[1:])),
        "n_price_changes": sum(a != b for a, b in zip(p, p[1:])),
        "rv_1s": sum(x * x for x in r1), "max_abs_ret_1s": max((abs(x) for x in r1), default=0.0),
        "n_active_sec": len(per_sec), "max_trades_per_sec": max(counts), "std_trades_per_sec": np.std(counts),
        "top_sec_share": max(counts) / n,
        "gap_min_us": min(gaps, default=np.nan), "gap_med_us": np.median(gaps) if gaps else np.nan,
        "gap_max_us": max(gaps, default=np.nan), "zero_gap_share": gaps.count(0) / len(gaps) if gaps else np.nan,
        "n_side_switches": sum(a != b for a, b in zip(buy, buy[1:])),
        "max_buy_run": runs(buy, True), "max_sell_run": runs(buy, False),
        "n_unique_qty": len(same), "max_same_qty_count": max(same.values()), "same_qty_share": 1 - len(same) / n,
        "qc_missing_ids": 0, "qc_dup_ids": 0, "qc_time_back": 0, "qc_flag": False,
    }


def test_columns_match_dictionary():
    text = (COMPONENT_ROOT / "docs" / "DATA_DICTIONARY.md").read_text(encoding="utf-8")
    part = text.split("## bars_1m")[1].split("## bars_1s")[0]
    documented = {c for row in re.findall(r"^\|[^|]*\|([^|]*)\|", part, re.M)[2:] for c in re.split(r"[,\s]+", row) if c}
    minute, sec, _ = barstore.compute_bars(make_trades(), DATE, "BTCUSDT")
    assert minute.shape == (1440, 49) and sec.shape[1] == 10
    assert set(minute.columns) == documented


@pytest.mark.parametrize("symbol", ["BTCUSDT", "ETHUSDT"])
def test_every_minute_column_equals_slow_reference(symbol):
    trades = make_trades(symbol, seed=3)
    trades = pd.concat([trades, trades.tail(1).assign(id=trades.id.max() + 1, time=DAY0_MS + 900 * 60_000)])   # a one-trade minute
    trades = trades.sort_values("time", kind="stable").assign(id=np.arange(len(trades)))
    minute, _, _ = barstore.compute_bars(trades, DATE, symbol)
    groups = trades.groupby((trades.time - DAY0_MS) // 60_000)
    assert minute.has_trades.sum() == len(groups) == 8
    for m, g in groups:
        want = slow_minute(g, barstore.LARGE_TIERS[symbol])
        assert set(want) == set(minute.columns) - {"ts_utc"}
        for col, value in want.items():
            np.testing.assert_allclose(float(minute[col].iloc[m]), float(value), rtol=1e-9, atol=1e-9, err_msg=f"{col} minute {m}")


def test_second_table_equals_slow_reference():
    trades = make_trades(seed=4)
    _, sec, _ = barstore.compute_bars(trades, DATE, "BTCUSDT")
    groups = list(trades.groupby(trades.time // 1000))
    assert len(sec) == len(groups)
    for (s, g), row in zip(groups, sec.itertuples()):
        assert row.ts_utc.timestamp() == s
        assert (row.open, row.high, row.low, row.close) == (g.price.iloc[0], g.price.max(), g.price.min(), g.price.iloc[-1])
        assert (row.n_trades, row.n_large, row.q_max) == (len(g), (g.qty >= 0.1).sum(), g.qty.max())
        np.testing.assert_allclose([row.volume, row.buy_volume], [g.qty.sum(), g.qty[~g.is_buyer_maker].sum()], atol=1e-9)


def test_microsecond_files_give_the_same_bars():
    trades = make_trades()
    a, a1, qa = barstore.compute_bars(trades, DATE, "BTCUSDT")
    b, b1, qb = barstore.compute_bars(trades.assign(time=trades.time * 1000), DATE, "BTCUSDT")
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(a1, b1)
    assert (qa["timestamp_unit"], qb["timestamp_unit"]) == ("milliseconds", "microseconds")


def test_row_order_in_the_file_does_not_matter():
    trades = make_trades()
    a, _, _ = barstore.compute_bars(trades, DATE, "BTCUSDT")
    b, _, _ = barstore.compute_bars(trades.sample(frac=1, random_state=1), DATE, "BTCUSDT")
    pd.testing.assert_frame_equal(a, b)


def test_empty_minutes_are_marked_not_filled():
    minute, _, qc = barstore.compute_bars(make_trades(), DATE, "BTCUSDT")
    empty = minute[~minute.has_trades]
    assert len(empty) == qc["minutes_missing"] == 1433
    assert empty[["open", "high", "low", "close", "vwap"]].isna().all().all()
    assert (empty[["n_trades", "volume", "lg1_n"]] == 0).all().all()
    assert str(minute.ts_utc.dtype) == "datetime64[ns, UTC]"


def test_bad_ids_and_times_are_flagged_in_their_minute():
    t = pd.DataFrame({"id": [1, 2, 5, 5, 6], "price": 100.0, "qty": 1.0, "quote_qty": 100.0,
                      "time": DAY0_MS + np.array([0, 10, 60_000, 60_010, 60_005]), "is_buyer_maker": False})
    minute, _, qc = barstore.compute_bars(t, DATE, "BTCUSDT")
    assert minute.qc_flag.tolist()[:3] == [False, True, False]
    assert minute.loc[1, ["qc_missing_ids", "qc_dup_ids", "qc_time_back"]].tolist() == [2, 1, 1]
    assert (qc["id_missing_total"], qc["id_duplicates"], qc["time_decreasing"]) == (2, 1, 1)


def test_trades_of_other_days_are_left_out():
    t = make_trades(n=50)
    late = t.tail(1).assign(id=t.id.max() + 1, time=DAY0_MS + 86_400_000)
    a, _, _ = barstore.compute_bars(t, DATE, "BTCUSDT")
    b, _, qc = barstore.compute_bars(pd.concat([t, late]), DATE, "BTCUSDT")
    pd.testing.assert_frame_equal(a, b)
    assert qc["outside_day"] == 1


def test_a_block_of_repeated_rows_is_counted_once():
    t = make_trades()
    a, a1, _ = barstore.compute_bars(t, DATE, "BTCUSDT")
    b, b1, qc = barstore.compute_bars(pd.concat([t.head(500), t]), DATE, "BTCUSDT")
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(a1, b1)
    assert (qc["repeated_rows_dropped"], qc["id_duplicates"]) == (500, 0)

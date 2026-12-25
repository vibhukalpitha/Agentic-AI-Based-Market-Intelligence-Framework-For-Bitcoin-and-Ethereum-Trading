"""Features against a slow reference that starts from the raw trades, and exact causal scaling."""
import numpy as np
import pandas as pd
import pytest

from c03.common import config
from c03.data import barstore
from c03.features import normalise, trade_features
from conftest import DATE, DAY0_MS, make_trades
from test_barstore import runs


def imbalance(q, buy):
    return (sum(x for x, b in zip(q, buy) if b) - sum(x for x, b in zip(q, buy) if not b)) / sum(q) if q else 0.0


def slow_features(g, last_close, past_volumes, t1):
    p, q, buy = g.price.tolist(), g.qty.tolist(), [not b for b in g.is_buyer_maker]
    n, vol = len(p), sum(q)
    sec = {}
    for t, price in zip(g.time, p):
        sec.setdefault(t // 1000, []).append(price)
    counts = [len(x) for x in sec.values()] + [0] * (60 - len(sec))
    r1 = np.diff(np.log([x[-1] for x in sec.values()]))
    big, small = [i for i in range(n) if q[i] >= t1], [i for i in range(n) if q[i] < 0.1 * t1]
    gaps = np.diff(g.time)
    return {
        "flow_imbalance": imbalance(q, buy), "count_imbalance": (2 * sum(buy) - n) / n,
        "large_imbalance": imbalance([q[i] for i in big], [buy[i] for i in big]),
        "small_imbalance": imbalance([q[i] for i in small], [buy[i] for i in small]),
        "longest_run_share": max(runs(buy, True), runs(buy, False)) / n,
        "side_switch_rate": sum(a != b for a, b in zip(buy, buy[1:])) / (n - 1) if n > 1 else 0.0,
        "log_volume": np.log(vol), "log_trades": np.log(n), "log_mean_size": np.log(vol / n),
        "volume_acceleration": np.log(vol / np.mean(past_volumes[-10:])) if len(past_volumes) >= 10 else np.nan,
        "large_share": sum(q[i] for i in big) / vol, "burst_cv": np.std(counts) / np.mean(counts),
        "top_second_share": max(counts) / n, "same_size_share": 1 - len(set(q)) / n,
        "top_size_share": max(q.count(x) for x in set(q)) / n, "zero_gap_share": np.mean(gaps == 0) if n > 1 else 0.0,
        "ret_1m": np.log(p[-1] / last_close) if last_close else np.nan, "range_1m": np.log(max(p) / min(p)),
        "rv_trade": np.sqrt(np.sum(np.diff(np.log(p)) ** 2)), "rv_1s": np.sqrt(np.sum(r1 ** 2)),
        "max_move_1s": np.abs(r1).max() if len(r1) else 0.0, "close_vwap_gap": np.log(p[-1] / (sum(g.quote_qty) / vol)),
    }


@pytest.mark.parametrize("symbol", ["BTCUSDT", "ETHUSDT"])
def test_every_feature_equals_slow_reference(symbol):
    rng = np.random.default_rng(5)
    trades = make_trades(symbol, seed=5)
    trades["time"] = np.sort(DAY0_MS + rng.choice(20, len(trades)) * 60_000 + rng.integers(0, 6000, len(trades)) * 10)   # 20 busy minutes
    trades = trades[(trades.time - DAY0_MS) // 60_000 != 13].assign(id=lambda d: np.arange(len(d)))                      # one empty minute
    minute, _, _ = barstore.compute_bars(trades, DATE, symbol)
    got = trade_features.compute(minute)
    last, past = None, []
    assert got.iloc[13, 1:].isna().all()
    for m, g in trades.groupby((trades.time - DAY0_MS) // 60_000):
        want = slow_features(g, last, past, barstore.LARGE_TIERS[symbol][0])
        assert set(want) == set(trade_features.feature_names())
        for name, value in want.items():
            np.testing.assert_allclose(got[name].iloc[m], value, rtol=1e-9, atol=1e-12, err_msg=f"{name} minute {m}")
        last = g.price.iloc[-1]
        past.append(g.qty.sum())


def test_every_feature_belongs_to_one_known_group():
    cfg = config.load("features")
    names = [f for g in cfg["groups"].values() for f in g]
    assert len(names) == len(set(names)) == 22 and set(cfg["groups"]) == set(cfg["labels"])


def random_features(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_t(3, (n, 3))
    x[:, 1] = np.where(rng.random(n) < 0.7, 0, x[:, 1])          # mostly one value: MAD is 0
    x[:, 2] = 5.0                                                # constant
    x[rng.random(n) < 0.1] = np.nan
    return pd.DataFrame(x, columns=["a", "b", "c"]).assign(ts_utc=pd.date_range("2024-01-01 00:20", periods=n, freq="min", tz="UTC"))


def test_scaling_equals_slow_reference(monkeypatch):
    monkeypatch.setenv("C03_CFG__FEATURES__NORMALISATION__WINDOW_MINUTES", "600")
    f = random_features()
    got = normalise.normalise(f)
    for i in [250, 700, 1500, 1501, 2999]:
        hour = i - (i + 20) % 60
        for c in "abc":
            past = f[c].iloc[max(hour - 600, 0):hour].dropna()
            if np.isnan(f["a"].iloc[i]) or len(past) < 300:
                assert np.isnan(got[c].iloc[i])
                continue
            dev = (past - past.median()).abs()
            scale = 1.4826 * dev.median() or 1.2533 * dev.mean()
            want = np.clip((f[c].iloc[i] - past.median()) / scale, -20, 20) if scale else 0.0
            np.testing.assert_allclose(got[c].iloc[i], want, rtol=1e-9)

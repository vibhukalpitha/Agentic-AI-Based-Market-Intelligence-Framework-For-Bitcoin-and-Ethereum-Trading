import numpy as np
import pandas as pd
import pytest

pytest.importorskip("numba")

from c03.orderbook import plant
from c03.common import config

BINS = config.load("orderbook")["bins_bp"]


@pytest.fixture(scope="module")
def table():
    """A quiet day: price 1000.00 that moves a little, two units waiting in every distance group."""
    rng, n = np.random.default_rng(0), plant.DAY
    middle = 100_000 + np.round(np.cumsum(rng.normal(size=n)) * 0.3)
    t = {"ts_utc": pd.date_range("2026-01-05", periods=n, freq="s", tz="UTC"), "bid": middle - 1, "ask": middle + 1, "messages": 10.0, "best_moves": 0.0}
    t |= {f"largest_{s}": 1.0 for s in plant.SIDES} | {f"largest_{s}_bp": 1.0 for s in plant.SIDES}
    t |= {f"{k}_{s}_{b:g}": v for k, v in (("depth", 2.0), ("added", 0.5), ("taken", 0.5)) for s in plant.SIDES for b in BINS}
    return pd.DataFrame(t)


def total(t, kind, side):
    return t[[f"{kind}_{side}_{b:g}" for b in BINS]].to_numpy().sum(axis=1)


def test_waiting_volume_appears_and_leaves_again(table):
    day = plant.Day(table)
    price = day.middle[5000] - 30                                      # 3 basis points below
    assert day.wait(0, price, 40.0, 5000, 5020) == 5020
    t = day.result()
    extra = total(t, "depth", "bid") - total(table, "depth", "bid")
    assert (extra[5000:5020] == 40).all() and extra[:5000].sum() == 0 and extra[5020:].sum() == 0
    assert (total(t, "added", "bid") - total(table, "added", "bid"))[5000] == 40 and (total(t, "taken", "bid") - total(table, "taken", "bid"))[5020] == 40
    assert (t.largest_bid[5000:5020] == 40).all() and t.largest_bid_bp[5000] == pytest.approx(3, abs=0.01)
    pd.testing.assert_frame_equal(t.filter(like="ask"), table.filter(like="ask"), check_dtype=False)


def test_a_reached_order_is_traded_and_the_event_ends(table):
    day = plant.Day(table)
    day.middle[5010:] -= 100
    assert day.wait(0, day.middle[5000] - 30, 40.0, 5000, 5060) == 5010


def test_pull_empties_one_side_and_the_volume_balances(table):
    day = plant.Day(table)
    day.pull(1, 0.9, 5, 5000, 5050, 10)
    t, near = day.result(), [b for b in BINS if b <= 5]
    d = t[[f"depth_ask_{b:g}" for b in near]].to_numpy()
    np.testing.assert_allclose(d[5000:5050], 0.2, rtol=1e-5)
    np.testing.assert_allclose(d[5059:5070], 2.0)
    assert (np.diff(d[5049:5060, 0]) > 0).all()
    assert t["taken_ask_1"][5000] == pytest.approx(0.05 + 1.8) and t["added_ask_1"][5050:5060].sum() > 1.8
    assert (t["depth_ask_10"] == 2).all() and (total(t, "depth", "bid") == 12).all()


def test_planted_day_is_repeatable_and_inside_the_ranges(table):
    (a, e), (b, f) = plant.plant_day(table, "BTCUSDT", "2026-01-05"), plant.plant_day(table, "BTCUSDT", "2026-01-05")
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(e, f)
    assert len(e) == 12 and e.pattern.value_counts().tolist() == [4, 4, 4] and e.start.min() >= 3600 and (np.diff(e.start) >= 1800).all()
    assert (e.end > e.start).all() and (e.end - e.start).max() < 600
    c = config.load("orderbook")["plant"]
    assert e[e.pattern == "O1_spoof"]["size"].between(*c["spoof"]["size"]).all() and e[e.pattern == "O3_pull"]["size"].between(*c["pull"]["share"]).all()
    outside = np.ones(plant.DAY, bool)
    for s, x in zip(e.start, e.end):
        outside[s:x + 1] = False
    pd.testing.assert_frame_equal(a[outside], table[outside], check_dtype=False)
    values = a.drop(columns="ts_utc").to_numpy()
    assert np.isfinite(values).all() and values.min() >= 0 and set(plant.plant_day(table, "ETHUSDT", "2026-01-05", ("O3_pull",))[1].pattern) == {"O3_pull"}


def test_version_b_plants_the_same_patterns_in_another_way(table):
    (a, e), (b, f) = (plant.plant_day(table, "BTCUSDT", "2026-01-05", copy=201, version=v) for v in "AB")
    pd.testing.assert_frame_equal(b, plant.plant_day(table, "BTCUSDT", "2026-01-05", copy=201, version="B")[0])
    assert e[["start", "pattern"]].equals(f[["start", "pattern"]]) and not a.equals(b) and (f.end > f.start).all()
    outside = np.ones(plant.DAY, bool)
    for s, x in zip(f.start, f.end):
        outside[s:x + 1] = False
    pd.testing.assert_frame_equal(b[outside], table[outside], check_dtype=False)
    values = b.drop(columns="ts_utc").to_numpy()
    assert np.isfinite(values).all() and values.min() >= 0
    o = f[f.pattern == "O1_spoof"].iloc[0]
    extra = (total(b, "depth", o.side) - total(table, "depth", o.side))[o.start:o.start + o.seconds]
    assert extra.max() > 2 and len(np.unique(extra.round(3))) > o.seconds / 2                                     # never quite still


def test_slow_pull_balances(table):
    day = plant.Day(table)
    gone = np.r_[np.linspace(0.2, 0.8, 4), np.full(20, 0.8), np.linspace(0.6, 0, 4)]
    day.pull_slowly(1, 5, 5000, gone)
    t = day.result()
    np.testing.assert_allclose(t["depth_ask_1"][5000:5028], 2 * (1 - gone), rtol=1e-5)
    assert t["taken_ask_1"][5000] == pytest.approx(0.5 * 0.8 + 0.4) and t["depth_ask_1"][5028] == 2 and (t["depth_ask_10"] == 2).all()

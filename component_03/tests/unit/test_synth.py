import datetime as dt

import numpy as np
import pandas as pd
import pytest

from c03.common import config
from c03.data import barstore
from c03.synth import injectors, plan, pumps, realism
from conftest import DATE, DAY0_MS


@pytest.fixture(scope="module")
def full_plan():
    return plan.build_plan()


@pytest.fixture(scope="module")
def trades():
    rng = np.random.default_rng(2)
    n = 60_000
    price = np.round(60_000 * np.exp(np.cumsum(rng.normal(0, 3e-6, n))), 2)
    qty = np.round(rng.lognormal(-4, 1.5, n), 5) + 1e-5
    return pd.DataFrame({"id": 500 + np.arange(n), "price": price, "qty": np.round(qty, 5), "quote_qty": price * np.round(qty, 5),
                         "time": np.sort(DAY0_MS + np.minimum(rng.beta(2, 2, n) * 86_400_000, 86_399_999).astype(np.int64)), "is_buyer_maker": rng.random(n) < 0.5})


def one_event(family, level="strong", version="A", start=600, seed=1):
    return pd.DataFrame([{"event_id": "x", "split": "TRAIN", "symbol": "BTCUSDT", "date": DATE, "version": version, "family": family, "level": level,
                          "start_minute": start, "seed": [seed]}])


def run(trades, family, **kw):
    mixed, events = injectors.inject(trades, DATE, "BTCUSDT", one_event(family, **kw))
    return mixed, events.iloc[0], barstore.compute_bars(mixed, DATE, "BTCUSDT")[0]


def test_plan_is_repeatable_and_splits_do_not_share_days(full_plan):
    pd.testing.assert_frame_equal(full_plan, plan.build_plan())
    splits = config.load("splits")["splits"]
    for name, g in full_plan.groupby("split"):
        assert g.date.nunique() == config.load("synth")["days_per_split"][name]
        assert g.date.min() > splits[name]["start"] and g.date.max() <= splits[name]["end"]
    assert full_plan.groupby("date").split.nunique().max() == 1
    assert full_plan.seed.map(tuple).is_unique


def test_plan_is_balanced_and_events_keep_their_distance(full_plan):
    a = full_plan[full_plan.version == "A"]
    per_cell = a.groupby(["split", "family", "level"]).size().unstack([1, 2])
    assert (per_cell.max(axis=1) - per_cell.min(axis=1)).max() <= 1
    cfg = config.load("synth")
    for _, g in a.groupby("date"):
        ends = [r.start_minute + plan.longest(r.family, cfg["families"][r.family]) for r in g.itertuples()]
        assert all(s - e >= cfg["min_gap_minutes"] for s, e in zip(g.start_minute[1:], ends)) and ends[-1] <= 1440


@pytest.mark.parametrize("version", ["A", "B"])
@pytest.mark.parametrize("family", list(injectors.FAMILIES))
def test_only_the_event_and_its_tail_change(trades, family, version):
    original = barstore.compute_bars(trades, DATE, "BTCUSDT")[0]
    mixed, event, minute = run(trades, family, version=version)
    assert realism.changed_minutes(original, minute, pd.DataFrame([event])) == (0, 1440 - (event.affected_until - event.start_minute))
    assert len(mixed) == len(trades) + event.added_trades and (mixed.qty > 0).all()
    assert mixed.time.is_monotonic_increasing and (np.diff(mixed.id) == 1).all()
    inside = slice(event.start_minute, event.end_minute - 1)
    assert minute.loc[inside, "n_trades"].sum() > original.loc[inside, "n_trades"].sum()
    again, _ = injectors.inject(trades, DATE, "BTCUSDT", one_event(family, version=version))
    pd.testing.assert_frame_equal(mixed, again)


def test_families_leave_their_own_signature(trades):
    normal = barstore.compute_bars(trades, DATE, "BTCUSDT")[0]
    _, e, m = run(trades, "F1_pump_dump")
    top = m.high[e.start_minute:e.end_minute].max() / normal.close[e.start_minute - 1]
    assert np.log(top) == pytest.approx(e.price_move, rel=0.15) and e.price_move > 0
    _, e, m = run(trades, "F2_wash")
    w = m.loc[e.start_minute:e.end_minute - 1]
    assert abs(w.signed_volume.sum()) < 0.1 * w.volume.sum() and w.same_qty_share.mean() > normal.same_qty_share.mean()
    assert abs(np.log(w.close.iloc[-1] / normal.close[e.end_minute - 1])) < 1e-4
    _, e, m = run(trades, "F3_rush_burst")
    assert m.top_sec_share[e.start_minute] > 2 * normal.top_sec_share[e.start_minute]
    _, e, m = run(trades, "F4_sweep")
    assert abs(m.signed_volume[e.start_minute]) > 0.6 * m.volume[e.start_minute] and m.volume[e.start_minute] > 5 * normal.volume.median()
    _, e, m = run(trades, "F6_drift")
    w = m.loc[e.start_minute:e.end_minute - 1]
    assert abs(w.signed_volume.tail(5).sum()) > abs(w.signed_volume.head(5).sum())


def test_wash_sizes_are_never_round(trades):
    mixed, e, _ = run(trades, "F2_wash")
    added = mixed.merge(trades[["time", "qty"]].drop_duplicates(), on=["time", "qty"], how="left", indicator=True).query("_merge == 'left_only'")
    assert (np.rint(added.qty * 1e5).astype(int) % 10 != 0).all()


@pytest.mark.parametrize("family", list(injectors.FAMILIES))
def test_stronger_level_means_more_activity(trades, family):
    moves = [run(trades, family, level=lv, seed=4)[1] for lv in ("weak", "medium", "strong")]
    size = [m.added_trades if family == "F3_rush_burst" else m.volume_multiple for m in moves]
    assert size[0] < size[1] < size[2]


def test_microsecond_days_keep_their_resolution(trades):
    fine = trades.assign(time=trades.time * 1000 + 7)
    mixed, e = injectors.inject(fine, DATE, "BTCUSDT", one_event("F4_sweep"))
    assert set(fine.time) <= set(mixed.time)


def test_pump_hold_out_cannot_be_opened():
    table = pd.DataFrame({"symbol": ["AAA", "BBB", "CCC", "CCC"], "exchange": ["binance", "yobit", "Binance", "binance"], "group": "g",
                          "date": ["2019-06-30", "2019-07-02", "2019-07-02", "2019-07-02"], "hour": "16:30"})
    assert pumps.select(table, "calibration").pair.tolist() == ["AAABTC"]
    assert pumps.select(table, "realism")[["pair", "announced_minute"]].values.tolist() == [["CCCBTC", 990]]
    with pytest.raises(ValueError):
        pumps.select(table, "v2_holdout")
    p = config.load("synth")["pump_events"]
    one = dt.timedelta(days=1)
    day = dt.date.fromisoformat
    assert day(p["calibration"]["end"]) + one == day(p["realism"]["start"]) and day(p["realism"]["end"]) + one == day(p["v2_holdout"]["start"])


def test_separability_knows_same_from_different():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(60, 5)), rng.normal(size=(60, 5))
    assert realism.separability(a, b, n_boot=50)["random_forest"]["auc"] < 0.7
    assert realism.separability(a, b + 3, n_boot=50)["random_forest"]["auc"] > 0.95

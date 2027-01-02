import datetime as dt

import numpy as np
import pandas as pd
import pytest

from c03.common import config
from c03.common.hashing import sha256_config
from c03.data import barstore
from c03.synth import injectors, plan, pump_model, pumps, realism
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


def fake_pump(seed, announced=700):
    """A quiet coin with a pump: price jumps 20% in half a minute, then gives most of it back."""
    rng = np.random.default_rng(seed)
    quiet = np.sort(rng.integers(0, 86_400_000, 3000))
    busy = np.sort(announced * 60_000 + (rng.exponential(0.25, 2000) % 1 * 240_000).astype(int))
    x = (busy - announced * 60_000) / 240_000
    price = np.r_[np.full(3000, 1.0) + rng.normal(0, 1e-3, 3000), 1 + 0.2 * np.minimum(x / 0.1, 1) * (1 - 0.7 * np.clip((x - 0.1) / 0.9, 0, 1))]
    t = pd.DataFrame({"time": np.r_[quiet, busy] + DAY0_MS, "price": price, "qty": np.round(rng.lognormal(0, 1, 5000), 2) + 0.01, "is_buyer_maker": rng.random(5000) < 0.4})
    return t.sort_values("time", kind="stable").assign(id=np.arange(5000), quote_qty=lambda d: d.price * d.qty).reset_index(drop=True)


@pytest.fixture(scope="module")
def model():
    made = [pump_model.make_template(fake_pump(k), DATE, 700) for k in range(6)]
    return pump_model.PumpModel(pd.concat([m[0].assign(template=k) for k, m in enumerate(made)]), pd.DataFrame([{"template": k, **m[1]} for k, m in enumerate(made)]))


def one_event(family, level="strong", version="A", start=600, seed=1):
    return pd.DataFrame([{"event_id": "x", "split": "TRAIN", "symbol": "BTCUSDT", "date": DATE, "version": version, "family": family, "level": level,
                          "start_minute": start, "seed": [seed]}])


def run(trades, family, model=None, **kw):
    mixed, events = injectors.inject(trades, DATE, "BTCUSDT", one_event(family, **kw), model)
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
def test_only_the_event_and_its_tail_change(trades, model, family, version):
    original = barstore.compute_bars(trades, DATE, "BTCUSDT")[0]
    mixed, event, minute = run(trades, family, model, version=version)
    assert realism.changed_minutes(original, minute, pd.DataFrame([event])) == (0, 1440 - (event.affected_until - event.start_minute))
    assert len(mixed) == len(trades) + event.added_trades and (mixed.qty > 0).all()
    assert mixed.time.is_monotonic_increasing and (np.diff(mixed.id) == 1).all()
    inside = slice(event.start_minute, event.end_minute - 1)
    assert minute.loc[inside, "n_trades"].sum() > original.loc[inside, "n_trades"].sum()
    again, _ = injectors.inject(trades, DATE, "BTCUSDT", one_event(family, version=version), model)
    pd.testing.assert_frame_equal(mixed, again)


def test_families_leave_their_own_signature(trades, model):
    normal = barstore.compute_bars(trades, DATE, "BTCUSDT")[0]
    _, e, m = run(trades, "F1_pump_dump", model)
    top = m.high[e.start_minute:e.end_minute].max() / normal.close[e.start_minute - 1]
    assert np.log(top) == pytest.approx(e.price_move, rel=0.15) and e.price_move > 0
    assert e.price_move == pytest.approx(65.4 * injectors.Day(trades, DATE, "BTCUSDT").sigma, rel=0.05)      # the level's price z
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
def test_stronger_level_means_more_activity(trades, model, family):
    moves = [run(trades, family, model, level=lv, seed=4)[1] for lv in ("weak", "medium", "strong")]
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
    later = pd.concat([table, table.tail(1).assign(date="2021-03-04")])
    assert pumps.select(later, "v2_holdout", hold_out=True)[["pair", "date"]].values.tolist() == [["CCCBTC", "2021-03-04"]]
    p = config.load("synth")["pump_events"]
    one = dt.timedelta(days=1)
    day = dt.date.fromisoformat
    assert day(p["calibration"]["end"]) + one == day(p["realism"]["start"]) and day(p["realism"]["end"]) + one == day(p["v2_holdout"]["start"])


def test_separability_knows_same_from_different():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(60, 5)), rng.normal(size=(60, 5))
    assert realism.separability(a, b, n_boot=50)["random_forest"]["auc"] < 0.7
    assert realism.separability(a, b + 3, n_boot=50)["random_forest"]["auc"] > 0.95


def test_template_describes_the_pump(model):
    s = model.summary.iloc[0]
    assert s.gain == pytest.approx(np.log(1.2), abs=0.02) and 2 <= s.minutes <= pump_model.MAX_MINUTES
    assert model.tapes[0].t.min() >= 0 and model.tapes[0].t.max() < s.minutes * pump_model.MIN


def test_versions_a_and_b_differ_and_repeat(model):
    a, b, b2 = (model.draw(v, np.random.default_rng(3), None) for v in "ABB")
    assert len(a[0]) != len(b[0]) and np.array_equal(b[1], b2[1])
    assert (np.diff(b[0]) >= 0).all() and abs(np.max(b[1]) - 1) < 0.6


@pytest.mark.parametrize("n", [40, 2000, 9000])
def test_resampling_changes_the_count_not_the_shape(model, n):
    tape = model.draw("A", np.random.default_rng(0), None)[:4]
    t, lp, zq, buy = pump_model.resample(tape, n, np.random.default_rng(1))
    assert abs(len(t) - n) <= 5 and (np.diff(t) >= 0).all() and t.max() <= tape[0].max()
    assert np.median(t) == pytest.approx(np.median(tape[0]), rel=0.5) and buy.mean() == pytest.approx(tape[3].mean(), abs=0.25)


def test_natural_strength_works_on_a_small_coin(model):
    coin = fake_pump(99, announced=200)
    mixed, e = injectors.inject(coin, DATE, "XYZBTC", one_event("F1_pump_dump", level="natural"), model)
    assert e.added_trades[0] > 0 and np.isfinite(mixed.qty).all() and np.allclose(mixed.qty * 100, np.rint(mixed.qty * 100))


def test_plan_did_not_move_with_the_repair(full_plan):
    """Repair round 1 changed how F1 looks, not where any event is."""
    assert sha256_config(full_plan.to_dict("list")).startswith("b1796f728d69")


def test_extra_days_are_new_train_days_and_keep_the_plan(full_plan):
    extra, cfg = plan.build_extension(), config.load("extension")
    assert len(extra) == cfg["train_days"] * config.load("synth")["events_per_day"] and set(extra.split) == {"TRAIN"} and set(extra.version) == {"A"}
    assert not set(extra.date) & set(full_plan.date) and extra.date.nunique() == cfg["train_days"] and extra.date.max() <= config.load("splits")["splits"]["TRAIN"]["end"]
    assert not set(extra.seed.map(tuple)) & set(full_plan.seed.map(tuple)) and extra.event_id.is_unique
    counts = extra.groupby(["family", "level"]).size()
    assert counts.max() - counts.min() <= 1
    pd.testing.assert_frame_equal(extra, plan.build_extension())
    assert plan.settings_hash() != plan.settings_hash(True)


@pytest.mark.parametrize("seed", range(6))
def test_fake_breakout_breaks_the_last_hour_and_comes_back(trades, seed):
    normal = barstore.compute_bars(trades, DATE, "BTCUSDT")[0]
    _, e, m = run(trades, "F8_fake_breakout", seed=seed, version="AB"[seed % 2])
    hour, inside = slice(e.start_minute - 60, e.start_minute - 1), m.loc[e.start_minute:e.end_minute - 1]
    beyond = 6 * injectors.Day(trades, DATE, "BTCUSDT").sigma
    past_high, past_low = np.log(inside.high.max() / normal.high[hour].max()), np.log(normal.low[hour].min() / inside.low.min())
    assert 0.7 * beyond < max(past_high, past_low) < 3 * beyond                                 # the real price also moves meanwhile
    assert abs(np.log(m.close[e.end_minute] / normal.close[e.end_minute])) < 1e-4                    # back at the real price
    half = len(inside) // 3
    assert np.sign(inside.signed_volume.head(half).sum()) == -np.sign(inside.signed_volume.tail(half).sum()) == (1 if past_high > past_low else -1)


def test_fake_breakout_days_are_new_test_days_and_never_training(full_plan):
    p, cfg = plan.build_fake_breakout(), config.load("fake_breakout")
    s = config.load("splits")["splits"]["TEST"]
    assert set(p.split) == {"TEST"} and set(p.family) == {plan.FAKE_BREAKOUT} and p.date.nunique() == cfg["days"] and p.date.between(s["start"], s["end"]).all()
    assert not set(p.date) & (set(full_plan.date) | set(plan.build_extension().date)) and len(p) == 2 * 8 * cfg["days"]
    assert plan.FAKE_BREAKOUT not in config.load("synth")["families"]
    assert len({plan.settings_hash(k) for k in (False, True, "fake_breakout")}) == 3


def test_placebo_is_the_same_dev_plan_with_almost_nothing_in_it(full_plan):
    p = plan.build_placebo()
    dev = full_plan[(full_plan.split == "DEV") & (full_plan.version == "A")]
    assert set(p.split) == {"DEV"} and p.event_id.is_unique and dict(p.groupby("version").strength.first()) == config.load("placebo")["strength"]
    for _, g in p.groupby("version"):
        assert g[["symbol", "date", "family", "level", "start_minute"]].values.tolist() == dev[["symbol", "date", "family", "level", "start_minute"]].values.tolist() and g.seed.tolist() == dev.seed.tolist()
    assert len({plan.settings_hash(k) for k in (False, True, "fake_breakout", "placebo")}) == 4


@pytest.mark.parametrize("family", [f for f in injectors.FAMILIES if f != "F8_fake_breakout"])
def test_placebo_keeps_the_place_and_is_tiny_against_a_usual_minute(trades, model, family):
    row, day = one_event(family, seed=4), injectors.Day(trades, DATE, "BTCUSDT")
    _, full = injectors.inject(trades, DATE, "BTCUSDT", row, model)
    mixed, small = injectors.inject(trades, DATE, "BTCUSDT", row.assign(version="A02", strength=0.02), model)
    a, b = full.iloc[0], small.iloc[0]
    minutes = a.end_minute - a.start_minute
    assert (a.start_minute, a.end_minute) == (b.start_minute, b.end_minute) and len(mixed) == len(trades.drop_duplicates()) + b.added_trades
    assert b.added_trades <= max(0.02 * minutes * np.exp(day.n_med) + 0.5, 1) and b.added_volume <= 0.02 * minutes * np.exp(day.v_med) + 1e-5 * b.added_trades
    assert abs(b.price_move) <= 0.02 * day.sigma + 1e-12 and np.sign(b.price_move) == np.sign(a.price_move)


@pytest.mark.parametrize("seed", range(6))
def test_marking_the_close_ends_at_a_full_hour_and_fades(trades, seed):
    normal = barstore.compute_bars(trades, DATE, "BTCUSDT")[0]
    _, e, m = run(trades, "F9_marking_close", seed=seed, version="AB"[seed % 2])
    d, sigma = e.end_minute - e.start_minute, injectors.Day(trades, DATE, "BTCUSDT").sigma
    added = m.volume - normal.volume
    assert e.end_minute % 60 == 0 and d in (3, 5, 10) and abs(e.end_minute - 600) <= 60
    assert added[e.end_minute - 1] > added[e.start_minute] > 0 and added.drop(range(e.start_minute, e.end_minute)).abs().max() < 1e-6
    assert abs(np.log(m.close[e.end_minute - 1] / normal.close[e.end_minute - 1])) > 7 * sigma and abs(e.price_move) == pytest.approx(10 * sigma)
    assert abs(np.log(m.close[e.end_minute + 10] / normal.close[e.end_minute + 10])) < 1e-6
    inside = m.loc[e.start_minute:e.end_minute - 1]
    assert np.sign(inside.signed_volume.sum()) == np.sign(e.price_move)


@pytest.mark.parametrize("seed", range(6))
def test_floor_or_ceiling_takes_the_movement_away_and_gives_it_back(trades, seed):
    normal = barstore.compute_bars(trades, DATE, "BTCUSDT")[0]
    _, e, m = run(trades, "F10_floor_ceiling", seed=seed, version="AB"[seed % 2])
    at = slice(e.start_minute, e.end_minute - 1)
    spread = lambda x: np.log(x.close.loc[at] / normal.close[e.start_minute - 1]).std()
    assert e.end_minute - e.start_minute in (15, 30, 45) and spread(m) < 0.4 * spread(normal)
    assert ((m.volume - normal.volume).loc[at] > 0).all() and abs(np.log(m.close[e.affected_until] / normal.close[e.affected_until])) < 1e-6
    assert abs((m.signed_volume - normal.signed_volume).loc[at].sum() / (m.volume - normal.volume).loc[at].sum()) > 0.5


def test_december_days_are_new_and_hold_either_the_new_or_the_known_patterns():
    p, cfg = plan.build_december(), config.load("december")
    pd.testing.assert_frame_equal(p, plan.build_december())
    assert p.date.between("2026-12-02", "2026-12-31").all() and p.event_id.is_unique and set(p.split) == {"LIVE_T"}
    new, known = (set(g[["symbol", "date"]].itertuples(index=False, name=None)) for _, g in p.groupby(~p.family.isin(cfg["families"])))
    assert len(new) == len(known) == 20 and not new & known and p.groupby(["symbol", "date", "version"]).size().eq(8).all()
    assert set(p[p.family.isin(cfg["families"])].family) == {"F9_marking_close", "F10_floor_ceiling"} and not set(cfg["families"]) & set(config.load("synth")["families"])
    assert len({plan.settings_hash(k) for k in (False, True, "fake_breakout", "placebo", "december")}) == 5

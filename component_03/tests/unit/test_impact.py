import json

import numpy as np
import pandas as pd
import pytest

from c03 import cli
from c03.data import barstore
from c03.impact import links, measure, run, survival


def minutes(days=16, seed=0):
    """Made-up minutes with a daily pattern."""
    rng, n = np.random.default_rng(seed), days * 1440
    busy = 1 + 0.5 * np.sin(2 * np.pi * np.arange(n) / 1440)
    vol = busy * 5e-4 * np.exp(rng.normal(0, 0.15, n))
    return pd.DataFrame({"ts_utc": pd.date_range("2024-01-01", periods=n, freq="min", tz="UTC"), "has_trades": True, "qc_flag": False, "rv_1s": vol ** 2,
                         "close": 60_000 * np.exp(np.cumsum(rng.choice([-1, 1], n) * vol)), "volume": busy * 10 * np.exp(rng.normal(0, 0.15, n))})


def disturbed(bars, start, end, lasts):
    """Volatility, volume and price move at eight times the usual until `lasts` minutes after `end`."""
    b, hit = bars.copy(), slice(start, end + lasts)
    move = np.diff(np.log(b["close"]), prepend=np.log(b["close"][0]))
    b.loc[b.index[hit], "rv_1s"] *= 64
    b.loc[b.index[hit], "volume"] *= 8
    move[hit] *= 8
    b["close"] = 60_000 * np.exp(np.cumsum(move))
    return b


def make(bars, alerts=()):
    flag = np.zeros(len(bars), bool)
    for a, b in alerts:
        flag[a:b + 1] = True
    return measure.Series(bars["ts_utc"], measure.indicators(bars), flag)


def test_planted_recovery_time_comes_back():
    errors, peaks = [], []
    for k, lasts in enumerate([5, 12, 25, 40, 60, 80] * 3):
        start = 15 * 1440 + 100 + 37 * k
        s = make(disturbed(minutes(seed=k), start, start + 3, lasts), [(start, start + 3)])
        e = s.event(start, start + 3, 30)
        assert e["recovered"]
        errors.append(abs(e["minutes"] - lasts))
        peaks.append(e["peak_volume"])
    assert np.median(errors) <= 1 and 6 < np.median(peaks) < 10


def test_quiet_moments_have_no_impact_and_the_daily_pattern_is_gone():
    s = make(minutes(seed=3))
    a, b = measure.pseudo_events(np.random.default_rng(0), s, np.array([1, 4]), 400)
    t = pd.DataFrame([s.event(x, y, 30) for x, y in zip(a, b)])
    assert all(0.93 < t[f"level_{n}"].median() < 1.07 for n in ("volatility", "volume", "price_move"))
    raw = minutes(seed=3)["volume"].to_numpy()[8 * 1440:].reshape(-1, 1440).mean(axis=0)
    plain = s.plain[8 * 1440:, 1].reshape(-1, 1440).mean(axis=0)
    assert np.ptp(pd.Series(plain).rolling(60).mean().dropna()) < 0.2 * np.ptp(pd.Series(raw).rolling(60).mean().dropna())


def test_a_new_alert_missing_minutes_or_the_horizon_are_censored():
    start, bars = 15 * 1440 + 100, minutes(seed=1)
    long = disturbed(bars, start, start + 3, 400)
    assert make(long, [(start, start + 3), (start + 24, start + 25)]).event(start, start + 3, 30)["minutes"] == 20
    e = make(long, [(start, start + 3)]).event(start, start + 3, 30)
    assert (e["minutes"], e["recovered"]) == (120, False)
    short = make(disturbed(bars, start, start + 3, 400).iloc[: start + 40], [(start, start + 3)]).event(start, start + 3, 30)
    assert (short["minutes"], short["recovered"]) == (36, False)


def test_what_is_usual_never_uses_later_days():
    a = minutes(seed=2)
    b = a.copy()
    b.loc[b.index[12 * 1440:], ["volume", "rv_1s"]] *= 50
    x, y = (measure.usual_for_the_hour(measure.indicators(t).to_numpy()) for t in (a, b))
    assert np.array_equal(x[: 13 * 1440], y[: 13 * 1440])


def test_controls_are_quiet_and_match_the_hour_and_the_kind_of_day():
    events = [(15 * 1440 + 100 * k, 15 * 1440 + 100 * k + 2) for k in range(1, 5)]
    s = make(minutes(30, seed=4), events)
    starts, ends = np.array(events).T
    picks = measure.controls(np.random.default_rng(0), s, starts, ends, 30)
    assert any(len(p) for p in picks)
    for a, p in zip(starts, picks):
        assert (p % 1440 // 30 == a % 1440 // 30).all() and ((s.times[p].day_of_week >= 5) == (s.times[a].day_of_week >= 5)).all()
        assert not any(s.alert[max(x - 120, 0):x + 123].any() for x in p)


def test_survival_curve_counts_censored_cases():
    m, r = [5, 10, 10, 20, 30], [True, True, False, True, False]
    share = survival.curve(m, r, 40)                       # by hand: 1/5; then 1 of 4 at risk; then 1 of 2
    assert share[4] == 0 and share[5] == pytest.approx(0.2) and share[10] == pytest.approx(1 - 0.8 * 0.75) and share[20] == pytest.approx(1 - 0.8 * 0.75 * 0.5)
    assert survival.median(share) == 20 and survival.median(survival.curve([5], [False], 40)) is None
    assert survival.summary(m, r, 120)["median_of_the_uncensored"] == 10


def test_impact_level_uses_earlier_alerts_only(monkeypatch):
    monkeypatch.setenv("C03_CFG__IMPACT__MIN_EARLIER_ALERTS", "4")
    levels = measure.impact_levels([1, 2, 3, 4, 2.5, 9, 0, 100])
    assert levels[:4] == [None] * 4 and levels[4:] == ["medium", "high", "low", "high"]


def test_commands_freeze_on_dev_and_keep_test_closed(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("C03_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("C03_CFG__SPLITS__SPLITS", json.dumps({"DEV": {"start": "2024-01-15", "end": "2024-01-28"}, "TEST": {"start": "2024-01-29", "end": "2024-01-30"}}))
    monkeypatch.setenv("C03_CFG__IMPACT__PLACEBO__EVENTS", "200")
    monkeypatch.setenv("C03_CFG__IMPACT__BOOTSTRAP", "50")
    (run.integrity.folder()).mkdir(parents=True)
    (run.integrity.folder() / "frozen.json").write_text(json.dumps({"levels": {"alert": 0.002, "watch": 0.006, "adaptive": False}, "adopted": True, "chosen": "X", "candidates": {"X": {"channels": [["a", "b"]]}}}))
    (tmp_path / "scores").mkdir()
    for k, symbol in enumerate(("BTCUSDT", "ETHUSDT")):
        b, p = minutes(28, seed=k), np.full(28 * 1440, 0.5)
        for d in range(14, 28):
            a = d * 1440 + 400 + 13 * d
            b, p[a:a + 3] = disturbed(b, a, a + 2, 20), 0.001
        for d, g in b.groupby(b["ts_utc"].dt.strftime("%Y-%m-%d")):
            barstore.write_parquet_atomic(g, barstore.paths(tmp_path / "barstore_v2", symbol, d)[0], {})
        t = pd.DataFrame({"ts_utc": b["ts_utc"], "fused": 0.0, "p": p, "a": np.where(p < 0.01, 3.0, 0.5), "b": 0.5}).iloc[14 * 1440:]
        t.to_parquet(tmp_path / "scores" / f"{symbol}_2024-01-15_2024-01-28.parquet", index=False)
    assert cli.main(["impact", "test"]) == 1
    assert cli.main(["impact", "dev"]) == 0
    r = run.read_json(run.folder(), "result_dev.json")
    assert r["alerts"] == 28 and r["with_controls"] > 0 and r["H-R1"]["pass"] and r["V5"]["pass"]
    assert 18 <= r["recovery"]["alerts"]["median_recovery_minutes"] <= 21 and r["recovery"]["controls"]["median_recovery_minutes"] <= 3
    assert len(pd.read_parquet(run.events_file("DEV"))) == 28
    assert r["H-R4"] is None and list(r["H-R2"]["by_level"]) == ["MODERATE"] and not r["H-R2"]["pass"]              # one level only: nothing to compare
    assert r["curves"]["alerts"][-1] >= 0.9 and r["curves"]["alerts"][5] < r["curves"]["controls"][5]
    assert "| volume |" in capsys.readouterr().out
    assert cli.main(["impact", "test"]) == 1 and "TEST stays closed" in capsys.readouterr().out
    monkeypatch.setenv("C03_CFG__IMPACT__SMOOTH_MINUTES", "7")
    assert cli.main(["impact", "dev"]) == 1


def test_more_evidence_and_larger_impact_go_together():
    rng, n = np.random.default_rng(0), 300
    grade, start = rng.integers(0, 3, n), pd.date_range("2025-10-01", periods=n, freq="5h", tz="UTC")
    size = 0.4 * grade + rng.normal(0, 0.5, n)
    t = pd.DataFrame({"start": start, "end": start + pd.Timedelta(minutes=2), "size": size, "evidence": np.array(links.evidence.LEVELS, object)[grade], "minutes": 5.0, "recovered": True, **{f"level_{m}": np.exp(size / 2) for m in ("volatility", "volume", "price_move")}})
    r = links.with_evidence(t)
    assert r["pass"] and r["mean"]["rank_correlation"] == r["peak"]["rank_correlation"] and list(r["by_level"]) == ["LIMITED", "MODERATE", "STRONG"] and r["by_level"]["STRONG"]["median_length"] == 3
    assert not links.with_evidence(t.assign(evidence=rng.permutation(t["evidence"])))["pass"]


def test_spread_and_depth_are_measured_on_order_book_days_only(tmp_path, monkeypatch):
    from c03.orderbook import build
    monkeypatch.setenv("C03_DATA_DIR", str(tmp_path))
    bars, day = minutes(16, seed=5), "2024-01-16"
    a = 15 * 1440 + 600
    state = np.full(len(bars), "NORMAL", object)
    state[[a, a + 1, a - 1440]] = "ALERT"                                                              # the third one is on a day without an order book
    seconds = pd.date_range(day, periods=86400, freq="s", tz="UTC")
    wide = (seconds >= bars["ts_utc"][a]) & (seconds < bars["ts_utc"][a] + pd.Timedelta(minutes=20))
    near = {f"depth_{s}_{b:g}": np.where(wide, 0.5, 2.0) if b <= 10 else 99.0 for s in ("bid", "ask") for b in (0.5, 1, 2, 5, 10, 20)}
    f = build.file_of("BTCUSDT", day)
    f.parent.mkdir(parents=True)
    pd.DataFrame({"ts_utc": seconds, "bid": 100_000.0 - np.where(wide, 5, 1), "ask": 100_000.0 + np.where(wide, 5, 1), **near}).to_parquet(f)
    m = links.book_minutes("BTCUSDT", day)
    assert len(m) == 1440 and m["depth"].iloc[0] == 20 and m["spread"].iloc[0] == pytest.approx(0.2)
    monkeypatch.setattr(links, "book_days", lambda split: [("BTCUSDT", day)])
    monkeypatch.setattr(run, "bars_and_state", lambda *_: (bars, state))
    r = links.with_book("TEST", 30)
    assert r["alerts"] == 1 and r["quiet_moments"] > 0 and r["indicators"]["depth"]["alerts"]["peak"] == 4 and r["indicators"]["spread"]["alerts"]["peak"] == 5
    assert 17 <= r["indicators"]["depth"]["alerts"]["median_recovery_minutes"] <= 20 and r["indicators"]["depth"]["quiet"]["median_recovery_minutes"] == 0


def test_the_order_book_test_days_stay_closed(monkeypatch):
    from c03.orderbook import build
    monkeypatch.setattr(build, "good_days", lambda part: [("BTCUSDT", {"TRAIN": "2025-07-03", "TUNE": "2026-06-05", "TEST": "2026-08-10"}[part])])
    assert links.book_days("TEST") == [("BTCUSDT", "2026-06-05")]

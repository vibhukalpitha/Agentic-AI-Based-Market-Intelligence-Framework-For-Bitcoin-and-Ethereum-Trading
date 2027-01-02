"""Protocol B1 on the small made-up market: models without the future, cases, impact and news."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from c03 import cli

CASE = {"title": "a case", "report": "2024-01-20 10:11", "correction": "2024-01-20 10:26", "model": "2024-01-17"}
STORED = {"title": "stored scores", "report": "2024-01-22 14:11", "correction": "2024-01-22 14:33", "model": None}


@pytest.fixture
def small_case(small, frozen, monkeypatch):
    from c03.engine import registry
    from c03.impact import run as impact_run
    from c03.pattern import study
    for k, v in {"REAL_BTC__CASES": json.dumps({"sec": CASE, "tariff": STORED}), "REAL_BTC__FIRST_MONTH": "2024-01-13", "REAL_BTC__LAST_MONTH": "2024-01-17", "PATTERN__TREES__ROUNDS": "5",
                 "REAL_BTC__NEWS__FIRST": "2024-01-18", "REAL_BTC__NEWS__LAST": "2024-01-28", "REAL_BTC__NEWS__OTHER_DAYS": "[-1, 1]", "REAL_BTC__NEWS__CPI": '{"clock": "08:30", "dates": ["2024-01-20", "2024-01-22"]}',
                 "REAL_BTC__NEWS__FOMC": '{"clock": "14:00", "dates": ["2024-01-19"]}', "IMPACT__USUAL__MIN_DAYS": "2", "IMPACT__PLACEBO__EVENTS": "40", "IMPACT__BOOTSTRAP": "50"}.items():
        monkeypatch.setenv(f"C03_CFG__{k}", v)
    registry.current()
    kept = {f: f.exists() for f in (study.folder(), impact_run.folder())}
    yield small
    for f, was_there in kept.items():                                  # other tests make these results with their own models
        if not was_there:
            shutil.rmtree(f, ignore_errors=True)


def test_models_know_nothing_after_their_month(small_case):
    from c03.models import train
    from c03.validate import real_btc
    data = train.load_data()
    seen = real_btc.cut(data, "2024-01-13").info
    assert seen.date[seen.split == "TRAIN"].max() < "2024-01-13" and len(data.clean_minutes(split="TRAIN")) and data.info["date"].to_numpy()[data.clean_minutes(split="TRAIN")].max() < "2024-01-13"
    from c03.models import unseen
    pools, _, _ = unseen.stretches(data)
    dated = data.info["version"].to_numpy() != "real"
    assert all(data.info["date"].to_numpy()[p[dated[p]]].max() < "2024-01-13" for p in (pools["normal"], pools["events"].ravel()))
    again = real_btc.cut(data, "2024-01-17").info
    assert "2024-01-16" in set(again.date[again.split == "TRAIN"]) and not (again.split == "DEV").any()


def test_cases_are_trained_apart_measured_once_and_never_released(small_case, monkeypatch, capsys, tmp_path):
    from c03.engine import bundle, registry
    from c03.validate import real_btc
    before = [v["version"] for v in registry.versions()]
    assert cli.main(["impact", "dev"]) == 0 and cli.main(["pattern", "dev"]) == 0
    assert cli.main(["realbtc", "measure"]) == 1 and "realbtc train" in capsys.readouterr().out
    assert cli.main(["realbtc", "train"]) == 0
    about = json.loads((real_btc.folder() / "versions" / "2024-01-17" / "manifest.json").read_text())
    assert about["trained_until"] == "2024-01-16" and [v["version"] for v in registry.versions()] == before and not (bundle.root() / "2024-01-17").exists()
    work, there, made = tmp_path / "work.bin", tmp_path / "there", real_btc.folder()                       # the same training on another machine, from the packed files alone
    assert cli.main(["move", "pack", "--real-btc", "--file", str(work)]) == 0
    monkeypatch.setenv("C03_DATA_DIR", str(there))
    assert cli.main(["move", "unpack", "--file", str(work)]) == 0
    names = [f.relative_to(there).as_posix() for f in there.rglob("*") if f.is_file()]
    assert not any("v2_holdout" in n or "realism" in n or "test_opened" in n or n.startswith("scores/") for n in names)
    assert cli.main(["realbtc", "train"]) == 0 and cli.main(["move", "results", "--file", str(tmp_path / "results.bin")]) == 0
    monkeypatch.setenv("C03_DATA_DIR", str(small_case))
    shutil.rmtree(made)
    assert cli.main(["move", "merge", "--file", str(tmp_path / "results.bin")]) == 0
    (made.parent / "moved_in.json").unlink()
    moved = json.loads((made / "versions" / "2024-01-17" / "manifest.json").read_text())
    assert moved["rank"] == about["rank"] and moved["fusion"] == about["fusion"] and [v["version"] for v in registry.versions()] == before
    monkeypatch.setattr(real_btc.train, "load_data", lambda: pytest.fail("trained a second time"))
    assert cli.main(["realbtc", "train"]) == 0
    capsys.readouterr()
    assert cli.main(["realbtc", "measure"]) == 0
    print(text := capsys.readouterr().out)
    assert "H-B1" in text and "Official news" in text
    r = json.loads((real_btc.folder() / "result.json").read_text())
    assert r["cases"]["sec"]["minutes"] == 31 and r["cases"]["tariff"]["minutes"] == 38 and r["news"]["moments"] == 3 and r["H-B2"]["of"] == 2
    assert r["cases"]["sec"]["signals"] and r["cases"]["tariff"]["signals"] is None and r["cases"]["sec"]["impact"]["window"]["first"] == "10:11"
    t = real_btc.month_scores("BTCUSDT", CASE)
    first, last = real_btc.window_of(CASE)
    k = int(np.searchsorted(t["ts_utc"], first))
    t.loc[k - 60:k + 200, "p"] = 0.5
    t.loc[k + 2:k + 6, "p"] = 0.0
    shown = real_btc.disturbance("BTCUSDT", t, first, last, t["ts_utc"].iloc[k + 2])
    assert (shown["alert"]["first"], shown["alert"]["last"]) == ("10:13", "10:17") and shown["window"]["peak_volume"] == r["cases"]["sec"]["impact"]["window"]["peak_volume"]
    monkeypatch.setattr(real_btc, "one_case", lambda *a: pytest.fail("measured a second time"))
    assert cli.main(["realbtc", "measure"]) == 0
    monkeypatch.setenv("C03_CFG__REAL_BTC__AFTER_CORRECTION_MINUTES", "60")
    assert cli.main(["realbtc", "measure"]) == 1


def test_only_an_alert_that_starts_inside_counts():
    from c03.validate import real_btc
    times = pd.Series(pd.date_range("2024-01-01", periods=3 * 1440, freq="min", tz="UTC"))
    t, p = pd.DataFrame({"ts_utc": times}), np.ones(len(times))
    p[1440 + 95:1440 + 110] = 0                                                                         # starts before the window and goes on inside it
    first = pd.Timestamp("2024-01-02 01:40", tz="UTC")
    assert not real_btc.in_window(t, real_btc.starts_of(p, 0.5), first, 31)
    p[1440 + 120] = 0
    starts = real_btc.starts_of(p, 0.5)
    assert real_btc.in_window(t, starts, first, 31) and not real_btc.in_window(t, starts, first, 20)
    p[2 * 1440 + 5] = 0
    share, n = real_btc.chance_of(t, real_btc.starts_of(p, 0.5), first.normalize(), 30)
    assert n == 48 and share == pytest.approx(1 / 48)                                                    # only the third day counts


def test_chance_of_several_cases():
    from c03.validate.real_btc import at_least
    assert at_least(0, [0.1, 0.5]) == pytest.approx(1) and at_least(2, [0.1, 0.5]) == pytest.approx(0.05) and at_least(1, [0.1, 0.5]) == pytest.approx(0.55)


def test_news_minutes_follow_the_clock_of_new_york():
    from c03.validate.real_btc import news_moments
    m = [(k, str(t)[:16]) for k, t in news_moments()]
    assert ("cpi", "2024-07-11 12:30") in m and ("cpi", "2025-01-15 13:30") in m and ("fomc", "2024-07-31 18:00") in m and ("fomc", "2025-01-29 19:00") in m
    assert sum(k == "cpi" for k, _ in m) == 28 and sum(k == "fomc" for k, _ in m) == 19

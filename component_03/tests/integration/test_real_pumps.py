"""Protocol V2 on made-up pumps: opened once, goes on after a stop, nothing may change after the opening."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("xgboost")

from c03 import cli
from c03.models import train
from c03.models.base import read_json, write_json
from c03.validate import level, price_check
from c03.validate import real_pumps as v


@pytest.fixture
def prepared(small, frozen, monkeypatch):
    """Models of 'round 1', released names and five pumps of 2020 and 2021 (copies of the made-up ones)."""
    from c03.common import paths
    from c03.pattern import study
    old = paths.models_dir() / "m1_round1"
    shutil.copytree(train.round_folder(), old, dirs_exist_ok=True)
    shutil.copy(train.round_folder() / "result_M1.json", old / "result_M1.json")
    monkeypatch.setenv("C03_CFG__VALIDATION__PUMPS__SYNTHETIC_ONLY__SETTINGS", train.settings()[:12])
    monkeypatch.setenv("C03_CFG__PATTERN__TREES__ROUNDS", "5")
    study.fit(*study.training_table()).save(study.folder() / study.settings(), {})
    write_json(study.folder(), "frozen.json", {"settings": study.settings(), "alpha": 0.2})
    source = sorted((paths.injected_dir() / "pumps").glob("realism_*.parquet"))
    events = pd.DataFrame([{"pair": f"C{k}BTC" if k < 3 else f"N{k}BTC", "date": f"202{k % 2}-08-0{k + 1}", "announced_minute": 1000, "period": "v2_holdout"} for k in range(5)])
    asked = []

    def fetch(raw, e, first=7, last=0):
        asked.append(e.pair)
        return None if e.pair == "N4BTC" else {"which": int(e.pair[1])}
    monkeypatch.setattr(v.build, "_fetch_pump", fetch)
    monkeypatch.setattr(v.pumps, "event_bars", lambda days, pair: pd.read_parquet(source[days["which"] % 3]))
    events["lists"] = ["sapienza", "sapienza+hu", "hu", "pumpsense", "hu"]
    monkeypatch.setattr(v.lists, "hold_out", lambda: (events, 2))
    monkeypatch.setattr(level, "product_level", lambda files, listed, *_: {"events": 0, "pass": False, "asked": [len(files), None if listed is None else len(listed)]})      # tested below
    yield asked
    shutil.rmtree(old)
    shutil.rmtree(v.folder(), ignore_errors=True)
    for f in (paths.injected_dir() / "pumps").glob("v2_holdout_[CN]*"):
        f.unlink()
    (study.folder() / "frozen.json").unlink()


def test_real_pumps_are_opened_once_and_go_on_after_a_stop(prepared, monkeypatch, capsys):
    assert cli.main(["validate", "ready"]) == 0 and "still closed" in capsys.readouterr().out and not prepared and not (v.folder() / "pumps_started.json").exists()
    assert cli.main(["validate", "report"]) == 1
    monkeypatch.setenv("C03_CFG__VALIDATION__STATUS", "proposal")
    assert cli.main(["validate", "open"]) == 1 and "still a draft" in capsys.readouterr().out and not prepared
    monkeypatch.setenv("C03_CFG__VALIDATION__STATUS", "frozen")
    score, seen = v.score_event, []

    def stops(*a):
        seen.append(a[0])
        if len(seen) == 3:
            raise KeyboardInterrupt
        return score(*a)
    monkeypatch.setattr(v, "score_event", stops)
    with pytest.raises(KeyboardInterrupt):
        cli.main(["validate", "open"])
    monkeypatch.setenv("C03_CFG__VALIDATION__PUMPS__MIN_RIGHT_NAMES", "0.1")
    capsys.readouterr()
    assert cli.main(["validate", "open"]) == 1 and "nothing may change" in capsys.readouterr().out
    monkeypatch.delenv("C03_CFG__VALIDATION__PUMPS__MIN_RIGHT_NAMES")
    assert cli.main(["validate", "open"]) == 0
    assert len(seen) == 5 and sorted(prepared) == ["C0BTC", "C1BTC", "C2BTC", "N3BTC", "N4BTC"]                 # nothing downloaded or scored twice
    r = json.loads((v.folder() / "result_pumps.json").read_text())
    assert (r["listed"], r["events"], r["without_complete_files"]) == (2, 2, ["N4BTC 2020-08-05"]) and r["on_new_coins"] == 1       # only C0 had a pump in the training
    assert {"fused", "price_only", "xgboost, planted events only", "transformer, planted events only"} <= set(r["detectors"]) and {f"H-V{k}" for k in range(1, 7)} <= set(r) and r["H-V2"]["budget_per_day"] == 0.2 and r["H-V6"]["asked"] == [2, 5]
    assert {n: x["pumps"] for n, x in r["by_list"].items()} == {"sapienza": 2, "hu": 1} and r["left_out_as_series"] == 2
    x = r["other_lists"]                                                                                                     # judged apart, with their own limits
    assert (x["listed"], x["events"]) == (3, 2) and {n: y["pumps"] for n, y in x["by_list"].items()} == {"hu": 1, "pumpsense": 1} and x["H-V6"]["asked"] == [2, 5]
    assert r["detectors"]["price_only"]["recall"] == 1.0 and sum(n for n, _ in r["detectors"]["fused"]["by_year"].values()) == 2
    assert set(r["stress"]) == {"BTCUSDT", "ETHUSDT"} and "H-V7" in capsys.readouterr().out
    before = (v.folder() / "result_pumps.json").read_bytes()                                                                 # the price rule without the cut, from the stored scores
    monkeypatch.setattr(v, "score_event", lambda *x: pytest.fail("scored a second time"))
    assert cli.main(["validate", "price-check"]) == 0 and "main list, 2 pumps" in capsys.readouterr().out
    p = read_json(v.folder(), price_check.NAME)
    assert p["main list"]["found"]["fused"]["2"] == r["detectors"]["fused"]["recall"] and p["main list"]["found"]["price_only"]["0.2"] == r["H-V2"]["price_only"] and p["other lists"]["pumps"] == 2
    assert p["main list"]["minus"]["price_only"]["0.2"] == r["H-V2"]["ci95"] and (v.folder() / "result_pumps.json").read_bytes() == before
    monkeypatch.setattr(v, "ready", lambda: pytest.fail("computed a second time"))
    assert cli.main(["validate", "open"]) == 0


def test_rehearsal_uses_the_earlier_pumps_and_leaves_the_hold_out_closed(prepared, monkeypatch, capsys):
    assert cli.main(["validate", "rehearse"]) == 0 and "no validation" in capsys.readouterr().out
    r = read_json(v.folder(), "result_rehearsal.json")
    assert r["events"] == 3 and not prepared and not (v.folder() / "pumps_started.json").exists()
    monkeypatch.setattr(v, "judge", lambda *a: pytest.fail("computed a second time"))
    assert cli.main(["validate", "rehearse"]) == 0


def test_price_check_waits_for_the_opening(small, capsys):
    assert cli.main(["validate", "price-check"]) == 1 and "not opened yet" in capsys.readouterr().out


def test_a_cut_rule_cannot_find_pumps_when_quiet_days_reach_the_cut():
    free = np.full((2, 8 * 1440), 1.0)
    free[:, 7 * 1440 + 100] = 90.0                                          # the pump
    free[:, 4 * 1440 + 100:7 * 1440:600] = 30.0                             # quiet days beyond the cut of 20
    s = [{n: x if n == price_check.FREE else np.minimum(x, 20.0) for n in price_check.SHOWN} for x in free]
    r = price_check.compare(s, [7 * 1440 + 100] * 2, ["A", "B"], [0.2])
    assert r["found"]["price_only"]["0.2"] == 0 and r["found"][price_check.FREE]["0.2"] == 1


def test_only_needed_minutes_are_scored():
    z = np.zeros((8 * 1440, 3))
    z[5 * 1440 + 7] = np.nan
    at = v.minutes_needed(z, 7 * 1440 + 100)
    assert at[0] == 4 * 1440 and 5 * 1440 + 7 not in at and at[-20:].tolist() == list(range(7 * 1440 + 95, 7 * 1440 + 115)) and len(at) == 3 * 1440 - 1 + 20


def test_first_alert_is_counted_from_the_announcement():
    s = np.full(8 * 1440, np.nan)
    s[7 * 1440 + 98] = s[7 * 1440 + 103] = 2.0
    assert v.found_at(s, 7 * 1440 + 100, 1.0) == -2 and np.isnan(v.found_at(s, 7 * 1440 + 100, 3.0))


REAL_LEVEL = level.product_level


def test_level_of_the_product_on_longer_histories(prepared, monkeypatch, capsys):
    files = train.pump_files("realism")
    listed = pd.DataFrame([dict(zip(("period", "pair", "date", "announced_minute"), (p := f.stem.split("_"))[:3] + [int(p[3])])) for f in files])
    monkeypatch.setattr(v.pumps, "load_events", lambda: listed)
    asked = []

    def fetch(raw, e, first=7, last=0):
        asked.append((e.pair, first))
        return None if len(asked) == 1 else {"file": files[e.Index]}

    def longer(days, pair):
        b = pd.read_parquet(days["file"])
        early = b.iloc[:7 * 1440]
        b = pd.concat([early, early.iloc[:1440], b], ignore_index=True)                                             # 7 + 1 + 8 days
        return b.assign(ts_utc=pd.date_range("2019-08-01", periods=len(b), freq="min", tz="UTC").astype(b["ts_utc"].dtype))
    monkeypatch.setattr(level.build, "_fetch_pump", fetch)
    monkeypatch.setattr(v.pumps, "event_bars", longer)
    monkeypatch.setattr(level, "long_file", lambda f, keep=v.folder(): keep / "long" / f.name)
    assert cli.main(["validate", "level"]) == 0 and "Budget for H-V2" in capsys.readouterr().out
    r = read_json(v.folder(), "result_level.json")
    assert r["events"] == len(files) - 1 and len(r["lost"]) == 1 and {d for _, d in asked} == {level.DAYS - 1}
    assert set(r["level"]["fused"]) == {"as_released", "thin_coins"} and not (v.folder() / "pumps_started.json").exists()
    found = list(r["limits"]["fused"]["found"].values())
    assert found == sorted(found, reverse=True)
    n = len(asked)
    monkeypatch.setattr(v, "score_event", lambda *a: pytest.fail("scored a second time"))
    (v.folder() / "result_level.json").unlink()
    assert cli.main(["validate", "level"]) == 0 and len(asked) == n                                               # downloads and scores are kept
    scorer, _, minutes, _ = v.ready()
    x = REAL_LEVEL(files, listed, scorer, minutes)
    assert x["events"] == len(files) - 1 and 0 <= x["alert"] <= 1 and len(x["above_chance_ci95"]) == 2 and len(asked) == n


def test_alerts_are_counted_at_the_pump_and_on_the_quiet_days():
    rng, at = np.random.default_rng(0), 15 * 1440 + 600
    s = rng.random(16 * 1440)
    s[:5 * 1440] = s[at + 15:] = np.nan
    s[13 * 1440 + 100], s[at + 2] = 8.0, 9.0
    thin = np.where(rng.random(len(s)) < 0.3, s, np.nan)
    thin[at + 2] = 9.0
    lv = {"alert": 1e-4, "watch": 3e-4, "adaptive": False}
    full = level.level_table([s], [at], lv, 0.5)
    assert full["alert"] == 1 and full["chance"] == 0 and 0.33 <= full["episodes_per_day"] <= 2 and full["no_answer"] == 0
    assert level.level_table([thin], [at], {**lv, "alert": 1e-3, "watch": 3e-3}, 0.5)["no_answer"] == 1 and level.level_table([thin], [at], {**lv, "alert": 1e-3, "watch": 3e-3}, 0.1)["alert"] == 1


def test_minutes_that_share_the_largest_value_are_counted():
    s = np.random.default_rng(1).random(8 * 1440)
    s[5 * 1440:5 * 1440 + 144] = 3.0
    d = level.limits_table([{"x": s}], [7 * 1440 + 100], [2])["x"]
    assert d["at_the_largest_value"] == round(144 / 4320, 4) and d["empty_before_them"] == 0


def test_new_lists_are_tried_on_late_2019_only(prepared, monkeypatch, capsys):
    t = pd.DataFrame([{"pair": f"{n}BTC", "date": f"2019-08-0{k + 1}", "announced_minute": 1000, "period": "extra", "lists": x} for k, (n, x) in enumerate((("C0", "sapienza+hu"), ("C1", "hu"), ("N2", "hu+pumpsense"), ("N4", "pumpsense")))])
    asked = []
    monkeypatch.setattr(v.lists, "events", lambda first, last, period, hold_out=False: asked.append((first, last, period, hold_out)) or (t, 1))
    assert cli.main(["validate", "lists"]) == 0 and "Good enough" in capsys.readouterr().out
    r = read_json(v.folder(), "result_lists.json")
    assert asked == [("2019-07-01", "2019-12-31", "extra", False)] and (r["listed"], r["events"], r["without_complete_files"]) == (3, 2, ["N4BTC 2019-08-04"])
    assert r["good_enough"] == {"hu": True, "pumpsense": True} and "C0BTC" not in prepared
    assert cli.main(["validate", "lists"]) == 0 and len(asked) == 1
    for f in (v.paths.injected_dir() / "pumps").glob("extra_*"):
        f.unlink()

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
    monkeypatch.setattr(v.pumps, "load_hold_out", lambda: events)
    yield asked
    shutil.rmtree(old)
    shutil.rmtree(v.folder(), ignore_errors=True)
    for f in (paths.injected_dir() / "pumps").glob("v2_holdout_[CN]*"):
        f.unlink()
    (study.folder() / "frozen.json").unlink()


def test_real_pumps_are_opened_once_and_go_on_after_a_stop(prepared, monkeypatch, capsys):
    assert cli.main(["validate", "ready"]) == 0 and "still closed" in capsys.readouterr().out and not prepared and not (v.folder() / "pumps_started.json").exists()
    assert cli.main(["validate", "report"]) == 1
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
    assert (r["listed"], r["events"], r["without_complete_files"]) == (5, 4, ["N4BTC 2020-08-05"]) and r["on_new_coins"] == 3       # only C0 had a pump in the training
    assert {"fused", "price_only", "xgboost, planted events only", "transformer, planted events only"} <= set(r["detectors"]) and {f"H-V{k}" for k in range(1, 6)} <= set(r)
    assert r["detectors"]["price_only"]["recall"] == 1.0 and sum(n for n, _ in r["detectors"]["fused"]["by_year"].values()) == 4
    assert set(r["stress"]) == {"BTCUSDT", "ETHUSDT"} and "H-V5" in capsys.readouterr().out
    monkeypatch.setattr(v, "ready", lambda: pytest.fail("computed a second time"))
    assert cli.main(["validate", "open"]) == 0


def test_rehearsal_uses_the_earlier_pumps_and_leaves_the_hold_out_closed(prepared, monkeypatch, capsys):
    assert cli.main(["validate", "rehearse"]) == 0 and "no validation" in capsys.readouterr().out
    r = read_json(v.folder(), "result_rehearsal.json")
    assert r["events"] == 3 and not prepared and not (v.folder() / "pumps_started.json").exists()
    monkeypatch.setattr(v, "judge", lambda *a: pytest.fail("computed a second time"))
    assert cli.main(["validate", "rehearse"]) == 0


def test_only_needed_minutes_are_scored():
    z = np.zeros((8 * 1440, 3))
    z[5 * 1440 + 7] = np.nan
    at = v.minutes_needed(z, 7 * 1440 + 100)
    assert at[0] == 4 * 1440 and 5 * 1440 + 7 not in at and at[-20:].tolist() == list(range(7 * 1440 + 95, 7 * 1440 + 115)) and len(at) == 3 * 1440 - 1 + 20


def test_first_alert_is_counted_from_the_announcement():
    s = np.full(8 * 1440, np.nan)
    s[7 * 1440 + 98] = s[7 * 1440 + 103] = 2.0
    assert v.found_at(s, 7 * 1440 + 100, 1.0) == -2 and np.isnan(v.found_at(s, 7 * 1440 + 100, 3.0))

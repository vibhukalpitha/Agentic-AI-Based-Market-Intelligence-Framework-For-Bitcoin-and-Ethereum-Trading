import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")

from c03 import cli, figures
from c03.common import config
from c03.data import barstore
from c03.orderbook import detector
from c03.scoring import integrity

FAMILIES = ["F1_pump_dump", "F2_wash", "F3_rush_burst"]
DAY = "2024-08-05"


def result():
    one = {"recall": 0.5, "ci95": [0.4, 0.6], "by_family": dict.fromkeys(FAMILIES, 0.5)}
    return {"detectors": {n: {v: one for v in ("A", "B", "F8 A", "F8 B")} for n in ("fused", "xgboost", "max_z")}, "H-S8": {"families": {f: {"unseen": 0.4, "best_rule": 0.2} for f in FAMILIES}},
            "burden": {"months": {f"{s} 2025-1{k}": 1.0 for s in ("BTCUSDT", "ETHUSDT") for k in range(3)}}, "alert_recall": {v: {"ALERT": 0.4, "WATCH or ALERT": 0.6} for v in ("A", "B", "F8 A", "F8 B")}}


@pytest.fixture
def stored(tmp_path, monkeypatch):
    """Result files of DEV and the scores of one known day; TEST is closed."""
    pytest.importorskip("numba")
    monkeypatch.setenv("C03_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(figures, "EVENTS", {DAY: "worldwide sell-off", "2025-10-10": "record wave of liquidations"})
    write = lambda folder, name, x: (folder.mkdir(parents=True, exist_ok=True), (folder / name).write_text(json.dumps(x)))
    candidates = {"SEQ4": {"seen": 0.9, "unseen": 0.5}, "SEQ4A": {"seen": 0.95, "unseen": 0.6, "channels": [["scan"]]}}
    write(integrity.folder(), "frozen.json", {"candidates": candidates})
    write(integrity.folder(), "refresh.json", {"candidates": candidates, "chosen": "SEQ4A", "adopted": True, "levels": {"alert": 0.003, "watch": 0.01, "adaptive": False}})
    write(integrity.folder(), "placebo.json", {"sets": {"A02": {"strength": 0.02, "recall": 0.0, "chance": 0.0}}, "pass": True})
    by = {"by_pattern": {"O1_spoof": 0.5}}
    write(detector.place(), "frozen.json", {"chosen": "SEQ", "best_rule": "rule_largest", "check": {"placebo": {"pass": False}}, "tune": {"detectors": {n: by for n in ("chosen", "xgboost", "rule_largest")}}})
    (tmp_path / "scores").mkdir()
    for symbol in config.load("data")["symbols"]:
        t = pd.date_range("2024-07-29", "2024-08-05 23:59", freq="min", tz="UTC")
        p = np.full(len(t), 0.5)
        p[-100:-90], p[-90:-70], p[0] = 0.001, 0.005, np.nan
        pd.DataFrame({"ts_utc": t, "p": p, "fused": -np.log10(p), "scan": 1.5}).to_parquet(tmp_path / "scores" / f"{symbol}_2024-07-29_2024-08-05.parquet")
        for d in ("2024-07-29", DAY):
            f = Path(barstore.paths(str(tmp_path / "barstore_v2"), symbol, d)[0])
            f.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"ts_utc": pd.date_range(d, periods=1440, freq="min", tz="UTC"), "close": np.linspace(100, 90, 1440)}).to_parquet(f)
    return tmp_path


def test_closed_results_are_not_drawn(stored, capsys):
    assert cli.main(["figures"]) == 0
    drawn = {f.stem for f in (stored / "figures").glob("*.png")}
    assert drawn == {"dev_refresh", "dev_placebo", f"event_{DAY}"}                                   # nothing of TEST, nothing of the order book
    out = capsys.readouterr().out
    assert f"{DAY} BTCUSDT: fused 3.00 (reached by 0 minutes of the week before, smallest p 0.00100); scan 1.5" in out
    assert "impact_size: `impact test` has not run" in out
    assert "event_2025-10-10: TEST is not opened yet" in out and "order_book: the order-book detector has not passed" in out


def test_everything_is_drawn_when_it_is_there(stored, monkeypatch, capsys):
    monkeypatch.setattr(figures, "EVENTS", {DAY: "worldwide sell-off"})
    (integrity.folder() / "result_test.json").write_text(json.dumps(result()))
    curve = np.linspace(0, 1, 121).tolist()
    impact = {"H-R1": {"indicators": {n: {"times_larger": 3.0, "ci95": [1.0, 1.2], "n": 9} for n in ("volatility", "volume", "price_move")}}, "curves": {"alerts": curve, "controls": curve},
              "recovery": {"alerts": {"median_recovery_minutes": 12}, "controls": {"median_recovery_minutes": None}}}
    (stored / "models" / "impact").mkdir()
    (stored / "models" / "impact" / "result_test.json").write_text(json.dumps(impact))
    f = detector.place() / "frozen.json"
    f.write_text(f.read_text().replace('"pass": false', '"pass": true'))
    assert cli.main(["figures"]) == 0 and "later" not in capsys.readouterr().out
    assert len(list((stored / "figures").glob("*.png"))) == 10
    (stored / "scores" / "ETHUSDT_2024-07-29_2024-08-05.parquet").unlink()
    assert cli.main(["figures"]) == 2 and "MISSING" in capsys.readouterr().out


def test_a_day_shows_the_same_states_as_the_score(stored):
    t = figures.scored_day("BTCUSDT", DAY, {"alert": 0.003, "watch": 0.01, "adaptive": False})
    assert len(t) == 1440 and (t.state == "ALERT").sum() == 10 and (t.state == "WATCH").sum() == 20
    assert (t.score[t.state == "ALERT"] < 40).all() and t.score[t.state == "WATCH"].between(40, 70).all() and (t.score[t.state == "NORMAL"] > 70).all()
    assert t.move.iloc[0] == 0 and t.move.iloc[-1] == pytest.approx(-10)
    adaptive = figures.scored_day("BTCUSDT", DAY, {"alert": 0.003, "watch": 0.01, "adaptive": True})
    assert len(adaptive) == 1440 and adaptive.score.notna().all()


def test_months_outside_the_range_are_named_with_their_side():
    r = result()
    r["burden"]["months"] |= {"BTCUSDT 2025-10": 1.31, "ETHUSDT 2025-11": 0.69, "ETHUSDT 2025-12": 1.3}
    high, low = figures.months_outside(r).splitlines()[1:]
    assert high.endswith("BTCUSDT 2025-10 1.31") and low.endswith("ETHUSDT 2025-11 0.69")


def test_the_line_under_the_title_fits_into_the_picture():
    import matplotlib as mpl
    curve = [0.5] * 121
    r = {"H-R1": {"indicators": {"volume": {"times_larger": 3.0, "ci95": [1.0, 1.2], "n": 1700}}}, "curves": {"alerts": curve, "controls": curve}, "recovery": {n: {"median_recovery_minutes": 9} for n in ("alerts", "controls")}}
    mpl.rcParams["font.family"] = "DejaVu Sans"                                                  # the font of Colab, wider than most
    for draw, x in ((figures.impact_size, r), (figures.impact_recovery, r), (figures.test_months, result()), (figures.test_families, {**result()}), (figures.test_alerts, result())):
        fig = draw(x)
        assert all(t.get_window_extent(fig.canvas.get_renderer()).x1 <= fig.bbox.x1 for t in fig.texts), draw.__name__

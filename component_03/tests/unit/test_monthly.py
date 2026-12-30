"""Protocol H7: alerts per month, from stored scores."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from c03.engine import evidence
from c03.scoring import integrity, monthly, run

LEVEL = 0.0034


def table(start, end, lift, seed):
    """Random scores; `lift` is added on the first seven days of a month to one minute of 100."""
    at = pd.date_range(start, end, freq="min", tz="UTC", inclusive="left")
    rng = np.random.default_rng(seed)
    s = rng.random(len(at))
    s[(at.day <= 7) & (rng.random(len(at)) < 0.01)] += lift
    return pd.DataFrame({"ts_utc": at, "fused": s, "p": integrity.p_values(s)})


@pytest.mark.parametrize("lift, holds", [(1.0, True), (0.0, False)])
def test_excess_at_the_start_of_the_months_is_seen(lift, holds):
    a = monthly.explain({"X": table("2024-07-01", "2025-07-01", lift, 0)}, LEVEL, "2024-07", "2025-06", skip=1)
    assert a["symbol_months"] == 11 and a["holds"] is holds
    if not holds:
        assert abs(a["later_days"] - 1) < 0.15 and a["too_many"] <= 1


def test_a_month_is_cut_into_its_days():
    at = pd.date_range("2024-07-01", "2024-08-01", freq="min", tz="UTC", inclusive="left")
    hit = np.asarray((at.day == 20) & (at.hour < 2))
    x = monthly.month_table(pd.DataFrame({"ts_utc": at}), hit, np.ones(len(at), bool), 0.01).iloc[0]
    assert x["first"] == 0 and x["without_worst"] == 0 and x["all"] == pytest.approx(120 / (31 * 1440) / 0.01) and x["later"] > x["all"]


def test_test_months_explain_but_never_compare(monkeypatch, tmp_path):
    monkeypatch.setenv("C03_DATA_DIR", str(tmp_path))
    t = {s: table("2024-07-01", "2026-12-01", 0.0, k) for k, s in enumerate(("BTCUSDT", "ETHUSDT"))}
    late = {s: x.assign(p=np.where(x["ts_utc"] >= "2025-10-02", 1.0, x["p"]), fused=np.where(x["ts_utc"] >= "2025-10-02", 0.0, x["fused"])) for s, x in t.items()}
    monkeypatch.setattr(integrity, "active", lambda: {"levels": {"alert": LEVEL, "watch": 0.011333, "adaptive": False}})
    monkeypatch.setattr(run, "is_opened", lambda: True)
    monkeypatch.setattr(monthly, "write_json", lambda *a: None)
    out = []
    for x in (t, late):
        monkeypatch.setattr(evidence, "past_scores", x.get)
        out.append(monthly.measure())
    assert out[0]["B"] == out[1]["B"] and out[0]["A"]["TEST, explanation only"] != out[1]["A"]["TEST, explanation only"]
    assert {b["symbol_months"] for b in out[0]["B"].values()} == {26} and out[0]["A"]["DEV and CAL"]["symbol_months"] == 28
    assert out[0]["B"]["fixed, 7 days (as released)"]["worth_a_test"] is False or out[0]["B"]["fixed, 7 days (as released)"]["inside"] >= 21
    assert "Worth a test" in monthly.markdown(out[0])

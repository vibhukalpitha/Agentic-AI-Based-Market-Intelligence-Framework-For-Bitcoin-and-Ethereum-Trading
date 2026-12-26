"""The whole S4 path on the small made-up market: choose, freeze, set levels, open TEST once."""
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("xgboost")

from c03 import cli
from c03.scoring import run


@pytest.fixture
def frozen(small):
    if not (run.folder() / "frozen.json").exists():
        assert cli.main(["models", "train"]) == 0 and cli.main(["models", "unseen"]) == 0 and cli.main(["score", "dev"]) == 0
    return json.loads((run.folder() / "frozen.json").read_text())


def test_dev_freezes_one_candidate_and_leaves_test_closed(small, frozen):
    c = frozen["candidates"]
    assert set(c) == {"MEAN3", "SEQ4", "SEQ5", "TWO"} and frozen["chosen"] in c
    best = max(x["mean"] for x in c.values())
    assert next(n for n, x in c.items() if x["mean"] >= best - 0.01) == frozen["chosen"]                   # simplest within the margin
    assert set(frozen["left_out"]) == set(frozen["H-S4"]["families"]) and set(frozen["fusion"]["channels"][0]) <= set(run.SINGLE)
    assert len(frozen["H-S4"]["families"]) == 4 and 0 < frozen["levels"]["alert"] < frozen["levels"]["watch"]
    assert frozen["levels"]["CAL_fixed"]["episodes_per_day"] <= 2
    scored = pd.concat([pd.read_parquet(f) for f in (small / "scores").glob("*2024-01-24.parquet")])
    assert scored.ts_utc.min() == pd.Timestamp("2024-01-17", tz="UTC") and scored.ts_utc.max() < pd.Timestamp("2024-01-25", tz="UTC")
    assert scored.p.notna().mean() > 0.9
    if not (run.folder() / "result_test.json").exists():
        assert not (small / "features" / "test_opened").exists()


def test_other_settings_keep_test_closed(frozen, monkeypatch):
    monkeypatch.setenv("C03_CFG__SCORING__TIE_MARGIN", "0.5")
    with pytest.raises(ValueError, match="TEST stays closed"):
        cli.main(["score", "test"])


def test_test_is_opened_once(small, frozen, monkeypatch, capsys):
    assert cli.main(["score", "test"]) == 0
    r = json.loads((run.folder() / "result_test.json").read_text())
    assert r["events"] == {"A": 8, "B": 8} and set(r["detectors"]) == {"fused", *run.SINGLE, *run.RULES}
    assert {"H-S1", "H-S2", "H-S3", "H-S6", "H-S7", "H-S8"} <= set(r) and len(r["burden"]["months"]) == 2
    monkeypatch.setattr(run, "injected_test_days", lambda d: pytest.fail("TEST was opened a second time"))
    capsys.readouterr()
    assert cli.main(["score", "test"]) == 0
    assert "not computed again" in capsys.readouterr().out
    with pytest.raises(ValueError, match="already opened"):
        cli.main(["score", "dev"])


def test_injected_day_uses_the_untouched_week_before(frozen):
    h = run.History.__new__(run.History)
    s = np.random.default_rng(0).normal(size=3 * 1440)
    h.tables = {"BTCUSDT": pd.DataFrame({"date": np.repeat(["2024-01-01", "2024-01-02", "2024-01-03"], 1440), "fused": s})}
    p = h.day_with_past("BTCUSDT", "2024-01-03", s[2880:])
    np.testing.assert_allclose(p, run.integrity.p_values(s)[2880:])


def test_pack_holds_scores_and_settings(small, frozen):
    assert cli.main(["score", "pack"]) == 0
    names = zipfile.ZipFile(small / "score_s4.zip").namelist()
    assert "models/s4/frozen.json" in names and any(n.startswith("scores/ETHUSDT") for n in names)

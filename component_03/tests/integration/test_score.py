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
        assert cli.main(["models", "train"]) == 0 and cli.main(["models", "unseen"]) == 0 and cli.main(["models", "relations"]) == 0 and cli.main(["models", "scan"]) == 0 and cli.main(["score", "dev"]) == 0
    return json.loads((run.folder() / "frozen.json").read_text())


def test_dev_freezes_one_candidate_and_leaves_test_closed(small, frozen):
    c = frozen["candidates"]
    assert set(c) == {"MEAN3", "SEQ4", "SEQ5", "TWO", "SEQ4A", "SEQ4G", "SEQ4AG", "SEQ4_S", "SEQ4A_S"} and frozen["chosen"] in c
    best = max(x["mean"] for x in c.values())
    assert next(n for n, x in c.items() if x["mean"] >= best - 0.01) == frozen["chosen"]                   # simplest within the margin
    assert set(frozen["left_out"]) == set(frozen["H-S4"]["families"]) and set(frozen["fusion"]["channels"][0]) <= set(run.SINGLE)
    assert len(frozen["H-S4"]["families"]) == 4 and 0 < frozen["levels"]["alert"] < frozen["levels"]["watch"]
    assert {"H-G1", "H-G2", "H-N1"} <= set(frozen)
    assert frozen["levels"]["CAL_fixed"]["episodes_per_day"] <= 2
    scored = pd.concat([pd.read_parquet(f) for f in (small / "scores").glob("*2024-01-24.parquet")])
    assert scored.ts_utc.min() == pd.Timestamp("2024-01-17", tz="UTC") and scored.ts_utc.max() < pd.Timestamp("2024-01-25", tz="UTC")
    assert scored.p.notna().mean() > 0.9
    if not (run.folder() / "result_test.json").exists():
        assert not (small / "features" / "test_opened").exists()


@pytest.fixture
def refreshed(small, frozen):
    if not (run.folder() / "refresh.json").exists():
        assert cli.main(["models", "refresh"]) == 0 and cli.main(["score", "refresh"]) == 0
    return json.loads((run.folder() / "refresh.json").read_text())


def test_refresh_never_sees_its_own_days(small, frozen, refreshed):
    from c03.models import refresh
    names = refresh.months("2024-01-17", "2024-01-24")
    assert names == ["2024-01-17", "2024-01-21"] and refresh.months("2024-01-23", "2024-01-24") == names[1:]
    assert refresh.month_of(["2024-01-10", "2024-01-20", "2024-01-21", "2024-01-24"], names).tolist() == [names[0], names[0], names[1], names[1]]
    for name in names:
        r, h = refresh.Recent(name), run.History.read("BTCUSDT", name, "2024-01-24")
        own = h[1][(h[0] >= pd.Timestamp(name, tz="UTC")).to_numpy()]
        assert len(r.ends(96)) > 4000 and not (r.x[:, None, 0] == own[None, ::50, 0]).any()


def test_refreshed_score_is_complete(small, frozen, refreshed):
    assert set(refreshed["candidates"]) == {"SEQ4", "SEQ4A", "SEQ4G", "SEQ4AG", "SEQ4_S", "SEQ4A_S"} and {"H-G1", "H-G2", "H-N1", "levels", "H-S4"} <= set(refreshed)
    gain = refreshed["candidates"][refreshed["chosen"]]["mean"] - frozen["candidates"][refreshed["chosen"]]["mean"]
    assert refreshed["gain"] == pytest.approx(gain, abs=1e-4) and refreshed["adopted"] == (gain >= 0.02 and refreshed["pump_loss"] <= 0.02)
    assert refreshed["levels"]["CAL_fixed"]["scored_share"] > 0.8          # one empty minute costs a long stretch


def test_other_settings_keep_test_closed(frozen, monkeypatch):
    monkeypatch.setenv("C03_CFG__SCORING__TIE_MARGIN", "0.5")
    with pytest.raises(ValueError, match="TEST stays closed"):
        cli.main(["score", "test"])


def test_the_work_moves_to_another_machine_and_back(small, frozen, refreshed, tmp_path, monkeypatch, capsys):
    from c03.data import move
    move.pack(tmp_path / "work.bin")
    monkeypatch.setenv("C03_DATA_DIR", str(tmp_path / "there"))
    move.unpack(tmp_path / "work.bin")
    there = tmp_path / "there"
    names = [f.relative_to(there).as_posix() for f in there.rglob("*.parquet")]
    assert not any("v2_holdout" in n or "test_opened" in n for n in names) and {n[-18:-8] for n in names if n.startswith("features/injected")} < {f"2024-01-{d}" for d in ("09", *range(10, 23))}
    assert pd.read_parquet(there / "features" / "BTCUSDT.parquet").ts_utc.max() == pd.Timestamp("2024-01-24 23:59", tz="UTC")
    shown = run.folder() / "refresh.json"                                      # the last step is done again there, from the packed files alone
    shown.unlink()
    assert cli.main(["models", "refresh"]) == 0 and cli.main(["score", "refresh"]) == 0 and cli.main(["score", "pack"]) == 0
    again = json.loads(shown.read_text())
    assert again["candidates"] == refreshed["candidates"] and again["levels"] == refreshed["levels"]
    move.results(tmp_path / "results.bin")
    monkeypatch.setenv("C03_DATA_DIR", str(small))
    before = (run.folder() / "refresh.json").read_text()
    (run.folder() / "refresh.json").unlink()
    move.merge(tmp_path / "results.bin")
    assert json.loads((run.folder() / "refresh.json").read_text())["chosen"] == json.loads(before)["chosen"]
    with pytest.raises(ValueError, match="not a results file"):
        move.merge(tmp_path / "work.bin")


def test_test_stays_closed_until_the_refresh_is_decided(frozen, refreshed, monkeypatch):
    f = run.folder() / "refresh.json"
    text = f.read_text()
    for content in (None, json.dumps({**refreshed, "adopted": True})):
        f.unlink() if content is None else f.write_text(content)
        with pytest.raises(ValueError, match="TEST stays closed"):
            cli.main(["score", "test"])
    f.write_text(text)


def test_test_is_opened_once(small, frozen, refreshed, monkeypatch, capsys):
    (run.folder() / "refresh.json").write_text(json.dumps({**refreshed, "adopted": False}))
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

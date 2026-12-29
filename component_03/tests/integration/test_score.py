"""The whole S4 path on the small made-up market: choose, freeze, set levels, open TEST once."""
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("xgboost")

from c03 import cli
from c03.scoring import opened, placebo, run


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


def decide(refreshed, adopted):
    (run.folder() / "refresh.json").write_text(json.dumps({**refreshed, "adopted": adopted}))


def close_again():
    """Only for these tests: forget that TEST was opened."""
    for name in ("result_test.json", "test_started.json", "month_ranks.json", "placebo.json"):
        (run.folder() / name).unlink(missing_ok=True)


def placebo_result(passed=True):
    """The result file of `score placebo` for the present settings."""
    (run.folder() / "placebo.json").write_text(json.dumps({**placebo.stamp(), "sets": {}, "pass": passed}))


def test_the_placebo_check_scores_like_the_history_and_closes_test(small, frozen, refreshed, monkeypatch, capsys):
    decide(refreshed, True)
    with pytest.raises(ValueError, match="score placebo"):
        cli.main(["score", "test"])
    decide(refreshed, refreshed["adopted"])                                    # the stored scores are those of the score in use
    z = run.History.read("ETHUSDT", "2024-01-19", "2024-01-20")[1]
    real = placebo.untouched()["ETHUSDT"]
    np.testing.assert_allclose(placebo.score_days(run.Detectors(), {("x", "ETHUSDT", "2024-01-20"): z})["x", "ETHUSDT", "2024-01-20"], real.loc[real["date"] == "2024-01-20", "fused"], atol=2e-3)
    decide(refreshed, True)
    assert cli.main(["score", "placebo"]) in (0, 2)
    r = json.loads((run.folder() / "placebo.json").read_text())
    assert {v: s["events"] for v, s in r["sets"].items()} == {"A02": 8, "A20": 8} and r["pass"] == (r["sets"]["A02"]["recall"] <= r["sets"]["A02"]["chance"] + 0.05)
    assert "Placebo" in capsys.readouterr().out and not run.is_opened()
    monkeypatch.setattr(placebo, "score_days", lambda *a: pytest.fail("computed a second time"))
    assert cli.main(["score", "placebo"]) == (0 if r["pass"] else 2)
    placebo_result(passed=False)
    with pytest.raises(ValueError, match="placebo check failed"):
        cli.main(["score", "test"])
    decide(refreshed, not refreshed["adopted"])                                # a result for another score does not count
    placebo_result()
    decide(refreshed, refreshed["adopted"])
    with pytest.raises(ValueError, match="score placebo"):
        cli.main(["score", "test"])
    (run.folder() / "placebo.json").unlink()


def test_test_stays_closed_until_everything_is_ready(small, frozen, refreshed, capsys):
    from c03.common import paths
    (run.folder() / "refresh.json").unlink()
    with pytest.raises(ValueError, match="TEST stays closed"):
        cli.main(["score", "test"])
    decide(refreshed, True)
    placebo_result()
    with pytest.raises(ValueError, match="models of the TEST months are missing"):
        cli.main(["score", "test"])
    place = paths.injected_dir("fake_breakout")
    place.rename(small / "away")
    assert cli.main(["score", "test"]) == 1 and "synth days --fake-breakout" in capsys.readouterr().err
    (small / "away").rename(place)
    assert not run.is_opened() and not (small / "features" / "test_opened").exists()
    (run.folder() / "placebo.json").unlink()


def test_test_without_refresh_is_opened_once(small, frozen, refreshed, monkeypatch, capsys):
    decide(refreshed, False)
    placebo_result()
    assert cli.main(["score", "test"]) == 0
    r = json.loads((run.folder() / "result_test.json").read_text())
    assert r["events"] == {"A": 8, "B": 8, "F8 A": 8, "F8 B": 8} and set(r["detectors"]) == {"fused", *run.SINGLE, *run.RULES}
    assert {"H-S1", "H-S2", "H-S3", "H-S6", "H-S7", "H-S8", "H-S9"} <= set(r) and "H-S10" not in r and len(r["burden"]["months"]) == 2
    monkeypatch.setattr(opened, "planted_days", lambda name: pytest.fail("TEST was opened a second time"))
    capsys.readouterr()
    assert cli.main(["score", "test"]) == 0
    assert "not computed again" in capsys.readouterr().out
    with pytest.raises(ValueError, match="already opened"):
        cli.main(["score", "dev"])
    close_again()


def test_test_with_the_models_of_its_months_on_another_machine(small, frozen, refreshed, tmp_path, monkeypatch, capsys):
    from c03.data import move
    from c03.engine import bundle, registry
    from c03.models import refresh
    decide(refreshed, False)
    with pytest.raises(ValueError, match="not adopted"):
        move.pack(tmp_path / "no.bin", test=True)
    decide(refreshed, True)
    move.pack(tmp_path / "work.bin", test=True)
    monkeypatch.setenv("C03_DATA_DIR", str(tmp_path / "there"))
    move.unpack(tmp_path / "work.bin")
    assert not [f for f in (tmp_path / "there").rglob("*") if "v2_holdout" in f.name]
    assert cli.main(["score", "placebo"]) in (0, 2)                            # from the packed files alone
    placebo_result()
    assert cli.main(["models", "test_months"]) == 0
    left_out = {m: {f.name.rsplit("_s", 1)[0] for f in (refresh.paths.models_dir() / "m4" / m).glob("without_*/*")} for m in ("2024-01-21", "2024-01-25", "2024-01-29")}
    assert left_out == {"2024-01-21": {"xgboost", "sequence_transformer"}, "2024-01-25": {"xgboost", "sequence_transformer"}, "2024-01-29": set()}
    start = opened.start({"settings": run.settings(), "refresh": refresh.settings(), "adopted": True, "fake_breakout": opened.plan.settings_hash("fake_breakout")})       # a first run that was stopped
    assert cli.main(["score", "test"]) == 0 and cli.main(["score", "pack"]) == 0
    r = json.loads((run.folder() / "result_test.json").read_text())
    inputs = [n for c in refreshed["candidates"][refreshed["chosen"]]["channels"] for n in c]
    assert r["opened"] == start and list(r["detectors"]) == ["fused", "without_refresh", *inputs, *run.RULES] and {"H-S9", "H-S10"} <= set(r)
    assert set(r["F8_without"]) == set(refreshed["H-S4"]["families"]) and "H-S10" in capsys.readouterr().out
    move.results(tmp_path / "results.bin")
    monkeypatch.setenv("C03_DATA_DIR", str(small))
    move.merge(tmp_path / "results.bin")

    # the released version gives the same scores as `score test` would for its month
    folder = bundle.write_first()
    about = json.loads((folder / "manifest.json").read_text())
    assert about["version"] == "2024-01-29" and about["trained_until"] == "2024-01-28" and about["levels"]["alert"] == refreshed["levels"]["alert"]
    scorer = registry.Scorer(folder)
    saved = json.loads((run.folder() / "month_ranks.json").read_text())["2024-01-29"]
    z = run.History.read("BTCUSDT", "2024-01-28", "2024-01-28")[1][-400:]
    table = scorer.table(z)
    for n in ("xgboost", "autoencoder"):
        s = np.mean([run.score_minutes(refresh.load("2024-01-29", n, k), z, about["window_minutes"]) for k in refresh.seeds(n)], axis=0)
        np.testing.assert_allclose(np.asarray(table[n])[-200:], run.TailRank(**saved["rank"][n])(s)[-200:], atol=1e-5)

    # the explanations of a TEST day use the very models that scored it
    from c03.engine import evidence
    times, z = run.History.read("ETHUSDT", "2024-01-25", "2024-01-26")
    saved = pd.read_parquet(next((small / "scores").glob("ETHUSDT_2024-01-25_*.parquet"))).set_index("ts_utc")["fused"]
    ours = pd.Series(evidence.MonthScorer("2024-01-25").table(z)["fused"], index=pd.DatetimeIndex(times))[lambda s: s.index >= "2024-01-25"].dropna()
    assert len(ours) > 1000
    np.testing.assert_allclose(ours, saved.reindex(ours.index), atol=2e-3)
    asked, scorer_of = set(), evidence.Planted.scorer_of
    monkeypatch.setattr(evidence.Planted, "scorer_of", lambda self, date: asked.add(date) or scorer_of(self, date))
    r = evidence.run_split("TEST")
    assert r["model_version"] == "the models of each month" and r["explanations"]["events"] > 0 and "H-U1" in r["evidence"] and "H-C1" in r["similar"] and min(asked) >= "2024-01-25"
    assert not (evidence.folder() / "part_test.json").exists() and "H-X1" in evidence.markdown(r)

    # names of patterns: version B and the pattern that was never shown are asked too
    from c03.pattern import study
    monkeypatch.setenv("C03_CFG__PATTERN__TREES__ROUNDS", "5")
    study.fit(*study.training_table()).save(study.folder() / study.settings(), {})
    study.write_json(study.folder(), "frozen.json", {"settings": study.settings(), "alpha": None})
    assert cli.main(["pattern", "test"]) == 1 and "stays closed for the names" in capsys.readouterr().out
    study.write_json(study.folder(), "frozen.json", {"settings": study.settings(), "alpha": 0.2})
    assert cli.main(["pattern", "test"]) == 0
    r = json.loads((study.folder() / "result_test.json").read_text())
    assert {"H-N1", "H-N2", "H-N3", "H-N4", "real_alerts"} <= set(r) and min(r[n]["alerts"] for n in ("A", "B", "F8")) > 0 and "H-N3" in capsys.readouterr().out
    assert cli.main(["pattern", "dev"]) == 1
    for f in ("result_test.json", "frozen.json"):
        (study.folder() / f).unlink()
    close_again()
    decide(refreshed, refreshed["adopted"])


def test_a_stopped_run_cannot_go_on_with_other_settings(frozen):
    opened.start({"settings": "a"})
    assert run.is_opened()
    with pytest.raises(ValueError, match="other settings"):
        opened.start({"settings": "b"})
    close_again()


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

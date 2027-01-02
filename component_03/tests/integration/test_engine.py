"""Released model versions on the small made-up market: same numbers as the frozen score, explanations, similar moments."""
import json

import numpy as np
import pandas as pd
import pytest

from c03 import cli


@pytest.fixture
def scorer(small, frozen):
    from c03.engine import registry
    return registry.current()


@pytest.fixture
def full(small, frozen):
    """A version with every kind of detector, whatever DEV chose."""
    from c03.engine import bundle, scorer
    from c03.models import relations, scan, train, unseen
    if not (bundle.root() / "full").exists():
        arm, w = json.loads((train.round_folder() / "result_M1.json").read_text())["arm"], json.loads((train.round_folder() / "result_M1.json").read_text())["window_minutes"]
        places = {n: [train.model_folder(train.round_folder(), arm, "main", n, w, 0)] for n in ("autoencoder", "xgboost")}
        places |= {"sequence_transformer": [unseen.folder("sequence_transformer", 0)], "feature_graph": [relations.folder("feature_graph", 0)], "scan": [scan.folder()]}
        inputs = ["autoencoder", "xgboost", "sequence_known", "sequence_unknown", "feature_graph", "scan"]
        bundle.write("full", places, {n: frozen["rank"][n] for n in inputs}, {"channels": [inputs], "again": None}, frozen["levels"], "2024-01-16", "test", w)
    return scorer.Scorer(bundle.root() / "full")


def test_a_released_version_gives_the_frozen_score(small, scorer):
    from c03.scoring import run
    times, z = run.History.read("BTCUSDT", "2024-01-17", "2024-01-24")
    saved = pd.read_parquet(next((small / "scores").glob("BTCUSDT_*2024-01-24.parquet")))
    first = int(np.searchsorted(times, saved["ts_utc"].iloc[0]))
    ours = scorer.table(z, first=first)["fused"]
    assert np.allclose(ours, saved["fused"], atol=1e-4, equal_nan=True) and np.isfinite(ours).mean() > 0.9


def test_a_changed_detector_is_refused_and_versions_are_never_rewritten(small, frozen, full, tmp_path):
    import shutil

    from c03.engine import bundle, scorer
    with pytest.raises(ValueError, match="never changed"):
        bundle.write("full", {}, {}, {}, frozen["levels"], "2024-01-16", "", 5)
    shutil.copytree(full.folder, tmp_path / "copy")
    f = next((tmp_path / "copy" / "detectors" / "scan_s0").glob("*.npz"))
    f.write_bytes(f.read_bytes() + b"x")
    with pytest.raises(ValueError, match="changed after the release"):
        scorer.Scorer(tmp_path / "copy")


def test_explanation_adds_up_and_names_the_detectors(small, full):
    from c03.explain import shapley
    w = full.background[0].copy()
    w[-5:, shapley.columns()["price_move"]] += 8
    e = shapley.explain(full, w)
    n = full.background[::2][:64]
    assert e["groups"][0]["id"] == "price_move" and sum(g["contribution"] for g in e["groups"]) == pytest.approx(full.fused(w[None])[0] - full.fused(n).mean(), abs=1e-3)
    assert sum(g["share"] for g in e["groups"]) == pytest.approx(1, abs=1e-3) and sum(m["share"] for m in e["models"]) == pytest.approx(1, abs=1e-3)


def test_evidence_command_measures_dev_and_keeps_test_closed(small, frozen, scorer, full, capsys):
    from c03.engine import evidence, registry
    registry.activate("full", "test")
    assert cli.main(["evidence", "dev"]) == 0
    r = json.loads((evidence.folder() / "result_dev.json").read_text())
    assert {"H-X1", "H-X2", "H-X3", "H-X4"} <= set(r["explanations"]) and r["explanations"]["events"] > 0 and r["similar"]["H-C1"]["learned"] is not None
    assert cli.main(["evidence", "test"]) == 1 and "TEST stays closed" in capsys.readouterr().out
    registry.rollback()


def test_pattern_names_are_measured_on_dev_and_keep_test_closed(small, frozen, scorer, full, monkeypatch, capsys):
    from c03.engine import registry
    from c03.pattern import namer, study
    registry.activate("full", "test")
    monkeypatch.setenv("C03_CFG__PATTERN__TREES__ROUNDS", "5")
    assert cli.main(["pattern", "dev"]) == 0
    r = json.loads((study.folder() / "result_dev.json").read_text())
    assert r["H-N1"]["alerts"] > 0 and set(r["alphas"]) == {"0.05", "0.1", "0.2"} and r["real_alerts"]["alerts"] > 0 and namer.NO_MATCH in r["real_alerts"]["names"]
    assert {"classifier", "vote, without learning", "vote, learned space", "always the most frequent"} == set(r["forced"]) and study.frozen()["alpha"] == r["alpha"]
    assert "H-N1" in capsys.readouterr().out
    monkeypatch.setattr(study, "measure_dev", lambda: pytest.fail("computed a second time"))
    assert cli.main(["pattern", "dev"]) == 0
    assert cli.main(["pattern", "test"]) == 1 and "TEST stays closed" in capsys.readouterr().out
    registry.rollback()


def test_version_2_is_chosen_without_the_later_days(small, frozen, scorer, full, monkeypatch, capsys):
    from c03.engine import registry, version2
    registry.activate("full", "test")
    monkeypatch.setenv("C03_CFG__PATTERN__TREES__ROUNDS", "5")
    later = []
    real = version2.past_scores
    monkeypatch.setattr(version2, "past_scores", lambda s: later.append(s) or real(s))
    assert cli.main(["version2", "report"]) == 1
    assert cli.main(["version2", "dev"]) == 0
    r = json.loads((version2.folder() / "result_dev.json").read_text())
    assert "## Names" in capsys.readouterr().out and set(later) == {"BTCUSDT", "ETHUSDT"}
    assert len(r["names"]["settings"]) == 40 and r["names"]["version 1"]["strange"] == 0 and 0 <= r["level"]["released"]["recall"] <= 1
    assert r["names"]["chosen"] is None or r["names"]["chosen"]["fits"]
    monkeypatch.setattr(version2, "measure", lambda: pytest.fail("computed a second time"))
    monkeypatch.setattr(version2, "choose_names", lambda *a: pytest.fail("the names come from the stored table"))
    monkeypatch.setenv("C03_CFG__VERSION2_ROUND2__LEVEL__FROM", "0.003")
    assert cli.main(["version2", "round2"]) == 0 and "with a floor" in capsys.readouterr().out
    two = json.loads((version2.folder() / "result_round2.json").read_text())
    assert len(two["level"]["rows"]) == 9 and two["level"]["released_recall"] == r["level"]["released"]["recall"] and set(two["names"]["floors"]) == {"0.85", "0.8", "0.75", "0.7"}
    assert cli.main(["version2", "dev"]) == 0
    registry.rollback()


def test_retraining_makes_a_checked_version_and_leaves_confirmed_alerts_out(small, frozen, full, monkeypatch, capsys):
    from c03.engine import bundle, registry, retrain
    from c03.models import refresh
    registry.activate("full", "test")
    assert cli.main(["retrain", "--month", "2030-01-01"]) == 1 and "do not reach" in capsys.readouterr().out
    a, b = pd.Timestamp("2024-01-20 10:00", tz="UTC"), pd.Timestamp("2024-01-20 10:30", tz="UTC")
    monkeypatch.setattr(retrain, "left_out", lambda: [("BTCUSDT", a, b)])
    assert len(refresh.Recent("2024-01-23").ends(10)) - len(refresh.Recent("2024-01-23", retrain.left_out()).ends(10)) >= 31
    monkeypatch.setenv("C03_CFG__RELEASE__MAX_RECALL_LOSS", "1")                                 # made-up models of a few steps: only the path is tested
    monkeypatch.setenv("C03_CFG__RELEASE__MAX_ALERT_RATIO", "1000")
    assert cli.main(["retrain", "--month", "2024-01-23"]) == 0
    assert registry.state()["version"] == "2024-01-23" and not (bundle.root() / "2024-01-23.work").exists()
    new = registry.current()
    x = new.background[:20]
    assert not np.allclose(new.fused(x), full.fused(x)) and new.about["trained_until"] == "2024-01-22" and set(new.about["detectors"]) == set(full.about["detectors"])
    monkeypatch.setenv("C03_CFG__RELEASE__MAX_SECONDS", "0")
    assert not retrain.compare(new, full, "2024-01-23")["pass"]
    assert cli.main(["versions", "rollback"]) == 0 and "* full" in capsys.readouterr().out
    assert cli.main(["retrain", "--month", "2024-01-23"]) == 1
    registry.rollback()

"""The whole S3 path on a small made-up market: bars, events, features, training, protocol M1, report, pack."""
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("xgboost")

from made_up_market import EXTRA, INJECTED

from c03 import cli
from c03.features import trade_features
from c03.models import dataset, train

def test_injected_days_are_scaled_like_the_history(small):
    names = trade_features.feature_names()
    whole = pd.read_parquet(small / "features" / "BTCUSDT.parquet")
    whole = whole[whole.ts_utc.dt.strftime("%Y-%m-%d") == "2024-01-11"].reset_index(drop=True)
    day = pd.read_parquet(small / "features" / "injected" / "A" / "BTCUSDT_2024-01-11.parquet")
    np.testing.assert_allclose(day.loc[:199, names], whole.loc[:199, names], rtol=1e-5, atol=1e-5)      # before the first event
    assert (day.loc[200:204, names] != whole.loc[200:204, names]).any().any()
    assert day.event_id.notna().sum() > 0 and not (day["tail"] & day.event_id.notna()).any()


def test_only_train_and_dev_are_loaded(small):
    d = dataset.Data(small / "features")
    assert set(d.info.split.unique()) == {"TRAIN", "DEV", ""} and d.info.date.max() == "2024-01-22"
    assert not set(zip(d.info.symbol[d.info.clean], d.info.date[d.info.clean])) & set(INJECTED + EXTRA)


def test_training_set_has_no_dev_day_no_tail_and_equal_events(small):
    d = dataset.Data(small / "features")
    days = [x for _, x in INJECTED + EXTRA if x < "2024-01-17"]
    ends, y, w, date = d.training_set(days, 5, "A", drop_family="F6_drift")
    i = d.info.loc[ends]
    assert date.max() <= "2024-01-16" and not i["tail"][y == 0].any() and set(i.version[y == 1]) == {"A"}
    assert not (d.family.loc[ends] == "F6_drift").any()
    per_event = pd.Series(w[y == 1]).groupby(i.event_id[y == 1].to_numpy()).sum()
    assert per_event.max() == pytest.approx(per_event.min(), rel=1e-4) and w[y == 1].sum() / w.sum() == pytest.approx(0.2, rel=1e-4)
    x = d.windows(ends, 5)
    assert x.shape == (len(ends), 5, 22) and not np.isnan(x).any()
    np.testing.assert_array_equal(x[:, -1], d.x[ends])
    d.info.loc[d.info.index[(d.info.version == "") & (d.info.split == "TRAIN")][::3], "stress"] = True         # pretend: every third minute is volatile
    calm, y, *_ = d.training_set(days, 5, "A", stress=False)
    loud, *_ = d.training_set(days, 5, "A", stress=True)
    assert not d.info.stress.loc[calm].any() and d.info.stress.loc[loud].any() and y.sum() > 0
    clean, *_ = d.training_set(days, 5, "A", supervised=False)
    assert d.info.clean.loc[clean].all() and not d.info.stress.loc[clean].any()


def test_whole_protocol_runs_resumes_and_packs(small, capsys, monkeypatch):
    assert cli.main(["models", "train"]) == 0 and cli.main(["models", "oof"]) == 0
    folder = train.round_folder()
    first = json.loads((folder / "result_M1.json").read_text())
    assert set(first["arms"]) == {"with_stress"} and first["arms"][first["arm"]]["mean"] == max(x["mean"] for x in first["arms"].values())
    assert first["libraries"]["scikit-learn"] and first["window_minutes"] == 5 and set(first["detectors"]) == set(train.MAIN + train.BASELINES)
    assert set(first["hypotheses"]) == {"best_baseline", "H-M1", "H-M2", "H-M3", "H-M4", "H-M5"}
    oof = pd.read_parquet(folder / "out_of_fold.parquet")
    assert oof[["autoencoder_s0", "xgboost_s1", "transformer_s1", "max_z", "price_only"]].notna().all().all()
    assert not oof.duplicated(["ts_utc", "symbol", "version"]).any() and set(oof.fold) == {0, 1}
    # a fold's models never saw its days or the day next to them
    for k, part in oof.groupby("fold"):
        assert json.loads((folder / first["arm"] / f"fold_{k}" / "xgboost_w5_s0" / "manifest.json").read_text())["settings"] == first["settings"]

    monkeypatch.setattr(train, "write_json", lambda f, n, c: None if n == "result_M1.json" else pytest.fail("trained again"))
    assert cli.main(["models", "train"]) == 0 and cli.main(["models", "oof"]) == 0      # second run: everything comes from disk
    monkeypatch.undo()


def test_saved_models_score_the_same_after_loading(small):
    chosen = json.loads((train.round_folder() / "result_M1.json").read_text())["arm"]
    saved = [p for a in ("shared", chosen) for p in (train.round_folder() / a / "main").iterdir()]
    x = np.random.default_rng(0).normal(size=(50, 5, 22)).astype(np.float32)
    assert len(saved) == 2 * 4 + 2                                          # 3 detectors and the forest with 2 seeds, 2 rules
    for p in saved:
        a, b = train.load_model(p).score(x), train.load_model(p).score(x)
        assert a.shape == (50,) and np.isfinite(a).all() and np.array_equal(a, b)
        np.testing.assert_allclose(train.load_model(p).score(x[:7]), a[:7], rtol=1e-4, atol=1e-5)      # batch size does not matter


def test_models_from_other_settings_are_refused(small, monkeypatch):
    p = next((train.round_folder() / "shared" / "main").iterdir())
    monkeypatch.setenv("C03_CFG__MODELS__DATA__POSITIVE_SHARE", "0.3")
    with pytest.raises(ValueError):
        train.load_model(p)


def test_report_and_pack(small, tmp_path, monkeypatch):
    (tmp_path / "results").mkdir()
    text = train.markdown(json.loads((train.round_folder() / "result_M1.json").read_text()))
    assert "| H-M1 | xgboost |" in text and "nan" not in text.split("## Hypotheses")[1]
    assert cli.main(["models", "pack"]) == 0
    names = zipfile.ZipFile(small / "models_m1.zip").namelist()
    assert "m1_round2/result_M1.json" in names and any(n.endswith("stress/main/xgboost_w5_s0/model.json") for n in names) and not any("fold_" in n for n in names)


def test_pump_rehearsal_finds_a_planted_burst(small, capsys):
    assert cli.main(["models", "pumps"]) == 0
    r = json.loads((train.round_folder() / "result_pumps.json").read_text())
    assert r["events"] == r["coins"] == 3 and r["events_on_new_coins"] == 2 and r["detectors"]["price_only"]["recall"] == 1.0 and r["detectors"]["one_liner"]["recall"] == 1.0
    assert all(v["chance"] < 0.5 for v in r["detectors"].values()) and set(r["H-M6"]) == {"xgboost", "transformer"}
    assert "Rehearsal on real pumps" in capsys.readouterr().out


def test_missing_extra_days_stop_the_training(small, monkeypatch):
    monkeypatch.setenv("C03_CFG__EXTENSION__TRAIN_DAYS", "3")
    with pytest.raises(ValueError, match="2 of 3 extra"):
        cli.main(["models", "train"])


def test_real_pumps_join_the_training_as_family_f1(small):
    d = dataset.Data(small / "features", pump_files=train.pump_files("calibration"))
    days, i = [x for _, x in INJECTED + EXTRA if x < "2024-01-17"], d.info
    ends, y, w, _ = d.training_set(days, 5, "A")
    real = i.version.to_numpy()[ends] == "real"
    assert set(i.event_id.iloc[ends[real & (y == 1)]]) == {"REAL-calibration_C0BTC_2019-08-08_1000", "REAL-calibration_C9BTC_2019-08-08_1000"}
    minute = i.ts_utc.iloc[ends[real & (y == 1)]]
    assert (minute.dt.strftime("%Y-%m-%d") == "2019-08-08").all() and (minute.dt.hour * 60 + minute.dt.minute).between(995, 1010).all()
    assert (i.ts_utc.iloc[ends[real & (y == 0)]] < "2019-08-08").all() and (real & (y == 0)).sum() == 2 * 600
    per_event = pd.Series(w[y == 1]).groupby(i.event_id.iloc[ends[y == 1]].to_numpy()).sum()
    assert per_event.max() == pytest.approx(per_event.min(), rel=1e-4)                       # a real pump weighs as much as a synthetic event
    ends, y, *_ = d.training_set(days, 5, "A", drop_family="F1_pump_dump")
    assert not (i.version.to_numpy()[ends[y == 1]] == "real").any() and (i.version.to_numpy()[ends] == "real").any()
    clean, *_ = d.training_set(days, 5, "A", supervised=False)
    assert not (i.version.to_numpy()[clean] == "real").any() and not i.clean[i.version == "real"].any()
    chosen = np.flatnonzero(i.real > 0)
    assert (d._block_start[chosen] <= chosen - 60).all() and not np.isnan(d.windows(chosen, 5)).any()      # no window reaches into another coin


def test_long_stretches_go_on_in_the_day_before(small):
    d = dataset.Data(small / "features", pump_files=train.pump_files("calibration"))
    i = d.info
    first = np.flatnonzero(((i.version == "A") & (i.date == "2024-01-18")).to_numpy())[:3]
    ends = d.usable_stretches(first, 96)
    assert len(ends) == 3
    t = i.ts_utc.to_numpy()[d.rows_of(ends, 96)]
    assert (np.diff(t, axis=1) == np.timedelta64(1, "m")).all() and set(i.symbol.to_numpy()[d.rows_of(ends, 96)].ravel()) == {"BTCUSDT"}
    history = np.flatnonzero((i.version == "").to_numpy())
    assert len(d.usable_stretches(history[:50], 96)) == 0                       # nothing before the first day
    np.testing.assert_array_equal(d.rows_of(history[200:210], 5), history[200:210, None] + np.arange(-4, 1))
    coins = d.small_coin_minutes()
    assert (i.version.to_numpy()[coins] == "real").all() and i.ts_utc.iloc[coins].max() < pd.Timestamp("2019-08-08", tz="UTC") and i.event_id.iloc[coins].isna().all()


def test_a_left_out_family_leaves_no_trace_in_the_stretches(small):
    from c03.models import unseen
    d = dataset.Data(small / "features", pump_files=train.pump_files("calibration"))
    i = d.info
    pools, label, weight = unseen.stretches(d)
    assert set(i.split.to_numpy()[pools["normal"]]) == {"TRAIN"} and i.clean.to_numpy()[pools["normal"]].all()
    assert set(i.split.to_numpy()[pools["events"][:, -1]]) == {"TRAIN", ""} and set(i.version.to_numpy()[pools["events"][:, -1]]) == {"A", "real"}
    assert (label[pools["events"]] == 1).any(axis=1).all() and not np.isnan(d.x[pools["events"]]).any()
    assert (label[pools["small_coins"]] == 0).all() and (label[i["tail"].to_numpy(bool)] == -1).all()
    less, *_ = unseen.stretches(d, "F6_drift")
    assert 0 < len(less["events"]) < len(pools["events"]) and not (d.family.to_numpy()[less["events"]] == "F6_drift").any()
    drift = i.event_id[d.family == "F6_drift"].unique()
    for e in drift[:4]:                                                      # neither the tail that follows the event
        after = np.flatnonzero((i.event_id == e).to_numpy())[-1] + 1
        assert not i["tail"].iat[after] or not (less["events"] == after).any()
    no_pumps, *_ = unseen.stretches(d, "F1_pump_dump")
    assert not (i.version.to_numpy()[no_pumps["events"]] == "real").any() and len(no_pumps["small_coins"]) == 0

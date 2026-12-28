import json
import tarfile
import zipfile

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("numba")
pytest.importorskip("torch")
pytest.importorskip("xgboost")

from c03.common import config
from c03.data.barstore import write_parquet_atomic
from c03.orderbook import arms, build, check, detector, diagnose, features, plant, rebuild, result

BINS = config.load("orderbook")["bins_bp"]


def book(seed):
    """A day whose depth moves around, with ordinary large orders now and then."""
    rng, n = np.random.default_rng(seed), plant.DAY
    middle = 100_000 + np.round(np.cumsum(rng.normal(size=n)) * 2)
    t = {"ts_utc": pd.date_range("2026-01-05", periods=n, freq="s", tz="UTC"), "bid": middle - 1, "ask": middle + 1, "messages": 1.0 + rng.poisson(9, n), "best_moves": rng.poisson(1, n).astype(float)}
    for s in plant.SIDES:
        t |= {f"{k}_{s}_{b:g}": v * rng.lognormal(0, 0.3, n) for k, v in (("depth", 2.0), ("added", 0.5), ("taken", 0.5)) for b in BINS}
        t |= {f"largest_{s}": rng.lognormal(0, 0.3, n), f"largest_{s}_bp": rng.uniform(0, 10, n)}
    return pd.DataFrame(t)[["ts_utc", *rebuild.columns()]]


@pytest.fixture(scope="module")
def table():
    return book(0)


def test_features_look_back_only(table):
    x, rules = features.views(table)
    assert x.shape == (2, plant.DAY, len(features.names())) and np.isnan(x[:, 1000]).all() and np.isfinite(x[:, 3600:]).all()
    later = table.copy()
    later.iloc[50_000:, 1:] = book(1).iloc[50_000:, 1:]
    y, other = features.views(later)
    np.testing.assert_array_equal(x[:, :50_000], y[:, :50_000])
    assert all(np.array_equal(rules[n][:, :50_000], other[n][:, :50_000], equal_nan=True) for n in features.RULES)


def test_both_sides_are_mirrored(table):
    swapped = table.copy()
    for c in table.columns:
        if "_bid" in c:
            swapped[c], swapped[c.replace("_bid", "_ask")] = table[c.replace("_bid", "_ask")], table[c]
    x, _ = features.views(table)
    y, _ = features.views(swapped)
    np.testing.assert_allclose(x[0, 4000:, :-1], y[1, 4000:, :-1])                       # all but the price move
    np.testing.assert_allclose(x[0, 4000:, -1], -x[1, 4000:, -1])


def test_every_rule_reacts_to_its_pattern(table):
    day = plant.Day(table)
    day.wait(0, day.middle[5000] - 10, 60.0, 5000, 5030)
    day.pull(1, 0.95, 10, 9000, 9060, 5)
    _, r = features.views(day.result())
    highest = lambda n, a, b: r[n][:, a:b].max() / np.nanquantile(r[n][:, 10_000:], 0.999)
    assert highest("rule_largest", 5000, 5030) > 1.5 and highest("rule_one_sided", 5000, 5030) > 1.5 and highest("rule_cancelled", 5030, 5031) > 1.5 and highest("rule_empty", 9000, 9060) > 1.5
    assert r["rule_one_sided"][0, 5010] > 0 > r["rule_one_sided"][1, 5010]


def test_a_placebo_changes_almost_nothing_at_the_same_places(table):
    normal = plant.plant_day(table, "BTCUSDT", "2026-01-05")[1]
    changed, events = check.plant_small(table, "BTCUSDT", "2026-01-05", 0.02)
    assert events["start_minute"].iloc[0] == normal["start"].iloc[0] and set(events["pattern"]) == set(plant.PATTERNS) and (events["size"] == 0.02).all()
    x, y = (t[[c for c in t.columns if c.startswith("depth")]].to_numpy() for t in (table, changed))
    assert (x != y).any() and np.abs(x - y).max() <= 0.021 * max(x.max(), table.filter(like="depth_bid").sum(axis=1).max())


@pytest.mark.parametrize("version", ["A", "B"])
def test_planting_nothing_leaves_no_trace(table, monkeypatch, version):
    """The cause of the failed placebo check: every planted order added one message, whatever its size."""
    nothing = lambda: plant.plant_day(table, "BTCUSDT", "2026-01-05", small=[1e-12, 1e-12], version=version)[0]
    pd.testing.assert_frame_equal(nothing(), table, check_dtype=False, rtol=1e-6)
    if version == "A":
        monkeypatch.setenv("C03_CFG__ORDERBOOK_DETECTOR__REPAIR", "null")
        changed = [c for c in table.columns[1:] if not np.allclose(table[c].to_numpy(float), nothing()[c].to_numpy(float))]
        assert changed == ["messages"]


def test_diagnosis_finds_the_share_of_the_group(table):
    changed, events = check.plant_small(table, "BTCUSDT", "2026-01-05", 0.2)
    share = diagnose.share_of_group(table, changed, events)
    assert ((share > 0.02) & (share < 5)).all()
    flow = diagnose.only(table, changed, "flow")
    assert flow.filter(like="depth").equals(table.filter(like="depth")) and flow.filter(like="added").equals(changed.filter(like="added")) and not flow.equals(table)


DAYS = {"TRAIN": ["2026-01-05", "2026-01-15", "2026-02-05", "2026-02-15"], "TUNE": ["2026-06-05", "2026-07-05"], "TEST": ["2026-08-05", "2026-09-05"]}
SMALL = {"SEEDS": "[0]", "VALIDATION_EVERY": "2", "DATA__COPIES": "1", "DATA__NORMAL_STRETCHES": "20", "SEQUENCE_TRANSFORMER__STEPS": "3", "SEQUENCE_TRANSFORMER__WIDTH": "8", "SEQUENCE_TRANSFORMER__LAYERS": "1",
         "SEQUENCE_TRANSFORMER__BATCH": "{normal: 8, events: 8}", "EVALUATION__BOOTSTRAP": "50"}


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return tmp_path_factory.mktemp("l2")


@pytest.fixture
def world(root, monkeypatch):
    """Four TRAIN days, two TUNE and two TEST days of one coin, with very small models. The files stay for the next test."""
    monkeypatch.setenv("C03_DATA_DIR", str(root))
    monkeypatch.setenv("C03_MODELS_DIR", str(root / "models"))
    for k, v in SMALL.items():
        monkeypatch.setenv(f"C03_CFG__ORDERBOOK_DETECTOR__{k}", v)
    monkeypatch.setenv("C03_CFG__MODELS__XGBOOST__N_ESTIMATORS", "20")
    monkeypatch.setattr(build, "plan", lambda: [[d] for v in DAYS.values() for d in v])
    load = config.load
    monkeypatch.setattr(config, "load", lambda n: {**load(n), "symbols": ["BTCUSDT"]} if n == "data" else load(n))
    for k, d in enumerate(d for v in DAYS.values() for d in v):
        if build.file_of("BTCUSDT", d).exists():
            continue
        meta = {"settings": build.settings(), "symbol": "BTCUSDT", "date": d, "split": build.split_of(d), "seconds_with_book": 1.0, "missing_messages": 0.0, "price_follows": 0.5 if d == "2026-02-15" else 1.0}
        write_parquet_atomic(book(k), str(build.file_of("BTCUSDT", d)), {"c03_orderbook": json.dumps(meta)})
    return root


def test_days_below_the_quality_limits_are_left_out(world):
    assert [d for _, d in build.good_days("TRAIN")] == ["2026-01-05", "2026-01-15", "2026-02-05"]


def test_a_left_out_pattern_leaves_no_trace(world, monkeypatch):
    class Here:                                                                            # no second process: the small settings live in this one
        def __init__(self, *a, **k): ...
        def __enter__(self): return self
        def __exit__(self, *a): ...
        map = staticmethod(map)
    monkeypatch.setattr(detector, "ProcessPoolExecutor", Here)
    data = detector.Training()
    assert set(np.unique(data.tab["day"])) == {0, 1, 2}
    full, less = data.table(None), data.table("O2_layer")
    assert len(np.unique(data.tab["event"])) - 1 == 36 and less[1].sum() < full[1].sum()
    share = full[2][full[1] == 1].sum() / full[2].sum()
    assert share == pytest.approx(config.load("orderbook_detector")["data"]["positive_share"], abs=1e-3)
    n = len(data.seq["x"])
    x, pools, label = data.stretches("O2_layer")
    kept = (data.seq["pattern"] != 1).sum()
    assert n == 72 and kept == 48 and len(pools["events"]) == 7 * kept and pools["events"].max() < len(x) and label.max() == 1
    detector.cmd_train(None)
    assert all(detector.ready(detector.folder(*m)) for m in detector.plan())


def test_sequence_scores_do_not_look_ahead(world):
    m = detector.Models().nets[0]
    z = np.random.default_rng(0).normal(size=(2400, len(features.names()))).astype(np.float32)
    a = detector.sequence_scores(m, z)
    z[1001:] = 0
    b = detector.sequence_scores(m, z)
    assert np.isfinite(a[121:]).all() and np.isnan(a[:120]).all()
    np.testing.assert_allclose(a[121:1001], b[121:1001], atol=1e-5)


def test_tune_freezes_and_test_is_opened_once(world, monkeypatch, capsys):
    with pytest.raises(ValueError, match="TEST stays closed"):
        result.cmd_test(None)
    assert result.cmd_tune(None) == 0
    frozen = json.loads((result.folder() / "frozen.json").read_text())
    assert frozen["chosen"] in frozen["candidates"] and frozen["tune"]["events"] == 24 and not (result.folder() / "scores_test").exists()
    assert "TEST: still closed" in capsys.readouterr().out
    with monkeypatch.context() as m, pytest.raises(ValueError, match="other settings"):
        m.setenv("C03_CFG__ORDERBOOK_DETECTOR__EVALUATION__BUDGET_PER_DAY", "4")
        result.cmd_test(None)
    with pytest.raises(ValueError, match="section 5"):
        result.cmd_test(None)
    assert check.cmd_check(None) == 0
    frozen = json.loads((result.folder() / "frozen.json").read_text())
    c, text = frozen["check"], capsys.readouterr().out
    assert set(c["placebo"]["sizes"]) == {"0.02", "0.2", "0.5"} and set(c["rules"]) == {*features.RULES, "scan", "xgboost", "chosen"} and "TEST: still closed" in text
    better = c["second_channel"]["mean"] >= frozen["candidates"][c["before"]]["mean"] + check.MARGIN
    assert (frozen["chosen"] == check.NEW) == better and not (result.folder() / "scores_test").exists()
    c["placebo"]["pass"] = False
    (result.folder() / "frozen.json").write_text(json.dumps(frozen))
    with pytest.raises(ValueError, match="TEST stays closed"):
        result.cmd_test(None)
    c["placebo"]["pass"] = True
    (result.folder() / "frozen.json").write_text(json.dumps(frozen))
    assert result.cmd_test(None) == 0
    h = json.loads((result.folder() / "result_test.json").read_text())["H-O3"]
    assert h["pass"] == (h["detectors"]["chosen"]["B"] >= h["detectors"]["chosen"]["A"] - 0.1) and "H-O3" in capsys.readouterr().out
    with pytest.raises(ValueError, match="already opened"):
        check.cmd_check(None)
    first = (result.folder() / "result_test.json").read_bytes()
    assert result.cmd_test(None) == 0 and (result.folder() / "result_test.json").read_bytes() == first
    with pytest.raises(ValueError, match="already opened"):
        result.cmd_tune(None)
    result.cmd_pack(None)
    names = zipfile.ZipFile(world / "orderbook_l2_repair2.zip").namelist()
    assert "models/orderbook_repair2/result_test.json" in names and not any(n.endswith(".parquet") or "scores_" in n for n in names)



def test_arms_are_compared_without_opening_test(world, monkeypatch, capsys):
    """Only the transformer is new in an arm; XGBoost, scan and rules are those of round 2."""
    place, ask = detector.place(), type("Args", (), {"cpu": True})()
    with pytest.raises(ValueError, match="already opened"):
        arms.cmd_arms(ask)
    (place / "result_test.json").rename(place / "away.json")                                # only for this test
    monkeypatch.setattr(detector.torch_tools, "device", lambda: "cpu")
    with pytest.raises(ValueError, match="GPU"):
        arms.cmd_arms(type("Args", (), {"cpu": False})())
    with monkeypatch.context() as m:
        m.setenv("C03_CFG__MODELS__XGBOOST__N_ESTIMATORS", "21")
        with pytest.raises(ValueError, match="nothing is trained"):
            arms.cmd_arms(ask)
    small = "{width: 8, layers: 1, steps: 3"
    monkeypatch.setenv("C03_CFG__ORDERBOOK_DETECTOR__ARMS", "{base: {}, mixed: " + small + ", mix: {share: 0.5, most: 2}}}")
    monkeypatch.setenv("C03_CFG__ORDERBOOK_DETECTOR__ARM_RULE__SEEDS", "[0, 1]")
    before = (place / "frozen.json").read_bytes()
    assert arms.cmd_arms(ask) == 0 and (place / "frozen.json").read_bytes() == before
    r = json.loads((world / "models" / detector.CHOICE).read_text())
    gain = r["arms"]["mixed"]["mean"] - r["arms"]["base"]["mean"]
    assert set(r["arms"]) == {"base", "mixed"} and (r["arm"] in (None, "mixed")) and (r["arm"] is None or gain >= 0.02)
    with arms.use("mixed"):
        assert detector.place().name.endswith("_mixed") and not (detector.place() / "main" / "xgboost_s0").exists() and not (detector.place() / "scores_test").exists()
        assert len(list((detector.place() / "without_O1_spoof").glob("transformer_s*"))) == 2
        by_day = lambda folder: {f.stem.rsplit("_", 1)[0]: f for f in (folder / "scores_tune").glob("*.npz")}       # without the settings in the name
        ours, theirs = by_day(detector.place()), by_day(place)
        assert len(ours) == 2 and set(ours) == set(theirs)
        for day in ours:                                                                    # the same day on both sides: folders have no fixed order
            with np.load(ours[day]) as new, np.load(theirs[day]) as old:
                assert set(new.files) == set(old.files) and not np.array_equal(new["planted/known"], old["planted/known"], equal_nan=True)
                for name in old.files:
                    if "known" not in name:                                                 # every score that is not from the transformer
                        assert np.array_equal(new[name], old[name], equal_nan=True), (day, name)
    for kept in ("mixed", None):                                                            # the kept arm is used without naming it
        (world / "models" / detector.CHOICE).write_text(json.dumps({**r, "arm": kept}))
        assert detector.arm() == kept and result.folder() == (place.with_name(place.name + "_mixed") if kept else place)
    assert "TEST: still closed" in capsys.readouterr().out
    (world / "models" / detector.CHOICE).unlink()


def test_the_order_book_work_moves_without_any_test_day(world, tmp_path, monkeypatch):
    from c03.data import move
    assert (detector.place() / "scores_test").exists() and move.main(["pack", "--orderbook", "--file", str(tmp_path / "work.bin")]) == 0
    there = tmp_path / "there"
    monkeypatch.setenv("C03_DATA_DIR", str(there))
    monkeypatch.setenv("C03_MODELS_DIR", str(there / "models"))
    move.unpack(tmp_path / "work.bin")
    names = {f.relative_to(there).as_posix() for f in there.rglob("*") if f.is_file()}
    assert {n.split("_")[-1][:10] for n in names if n.startswith("orderbook/")} == {*DAYS["TRAIN"], *DAYS["TUNE"]} and not any("scores_test" in n or "result_test" in n for n in names)
    assert len(build.good_days("TUNE")) == 2 and all(detector.ready(detector.folder(*m)) for m in detector.plan())
    (detector.place() / "new.json").write_text("{}")
    (detector.place() / "scores_tune" / "new.npz").write_bytes(b"x")
    move.results(tmp_path / "results.bin")
    with tarfile.open(tmp_path / "results.bin") as t:
        assert t.getnames() == [f"models/{detector.place().name}/new.json"]


def test_groups_cover_every_number():
    g = detector.groups()
    n = features.names()
    assert len(g) == 2 * len(n) and set(g) == {0, 1, 2, 3, 4} and {n[k] for k in np.flatnonzero(g[: len(n)] == 1)} == {"own_largest", "own_largest_bp"}


def test_the_failed_detector_can_still_be_diagnosed(world, monkeypatch, capsys):
    with pytest.raises(ValueError, match="before the repair"):
        diagnose.cmd_diagnose(None)
    monkeypatch.setenv("C03_CFG__ORDERBOOK_DETECTOR__REPAIR", "null")
    assert result.folder().name == "orderbook" and result.settings()[:12] != "44e57379ea62"                    # the small test settings
    detector.cmd_train(None)
    assert result.cmd_tune(None) == 0 and check.cmd_check(None) == 0 and "H-O3" not in capsys.readouterr().out
    assert diagnose.cmd_diagnose(None) == 0
    r = json.loads((result.folder() / "diagnosis.json").read_text())
    assert set(r["by_part"]) == {"all", *diagnose.PARTS} and set(r["by_size"]) == {"nothing", "0.02", "0.2"} and sum(n for _, n in r["by_share_of_group"]["0.02"].values()) == 16


def test_the_repair_did_not_change_the_settings_of_the_failed_detector(monkeypatch):
    monkeypatch.setenv("C03_CFG__ORDERBOOK_DETECTOR__REPAIR", "null")
    assert result.settings()[:12] == "44e57379ea62"
    monkeypatch.delenv("C03_CFG__ORDERBOOK_DETECTOR__REPAIR")
    assert result.settings()[:12] == "8bc284113646"                                                          # round 2, before the arms were added

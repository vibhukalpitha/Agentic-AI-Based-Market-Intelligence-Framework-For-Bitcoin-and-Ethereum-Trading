import numpy as np
import pytest

from c03.common import config
from c03.engine import bundle
from c03.explain import shapley
from c03.features.trade_features import feature_names
from c03.scoring import integrity
from c03.similar import index
from c03.uncertainty import evidence


def stretches(n, seed=0):
    return np.random.default_rng(seed).normal(0, 1, (n, 20, len(feature_names()))).astype(np.float32)


def test_contributions_are_exact_and_add_up():
    cols, back, w = shapley.columns(), stretches(8), stretches(1, 1)[0]
    mean = lambda x, g: x[:, :, cols[g]].mean(axis=(1, 2))
    additive = lambda x: 3 * mean(x, "price_move") + mean(x, "trade_flow")                       # the third group does nothing
    v = shapley.values(additive, w, back)
    c = shapley.shapley(v)
    assert c["volume_rush"] == pytest.approx(0, abs=1e-6) and sum(c.values()) == pytest.approx(v[max(v, key=len)] - v[()], abs=1e-6)
    assert c["price_move"] == pytest.approx(3 * (mean(w[None], "price_move")[0] - mean(back, "price_move").mean()), abs=1e-5)
    both = lambda x: mean(x, "price_move") * mean(x, "trade_flow")                               # shared effect: each gets half when normal is zero
    c = shapley.shapley(shapley.values(both, w, np.zeros_like(back)))
    assert c["price_move"] == pytest.approx(c["trade_flow"]) and c["price_move"] == pytest.approx(both(w[None])[0] / 2, abs=1e-6)


def test_evidence_level_counts_the_checks():
    p = np.array([0.5, 0.004, 0.0005, 0.0005, 0.0005, np.nan])
    state = integrity.states(p, 0.003, 0.01)
    ranks = {"a": np.array([0, 3, 3, 3, 3, np.nan]), "b": np.array([0, 0, 3, 3, 0, 3]), "c": np.zeros(6)}
    t = evidence.checks(p, state, ranks, np.ones(6, bool))
    assert t["rare"].tolist() == [False, False, True, True, True, False]
    assert t["lasting"].tolist() == [False, False, False, True, True, True]
    assert t["models_agree"].tolist() == [False, False, True, True, False, False]
    assert evidence.level(t).tolist() == ["LIMITED", "LIMITED", "MODERATE", "STRONG", "MODERATE", "LIMITED"] and evidence.highest(evidence.level(t)) == "STRONG"
    assert not evidence.checks(p, state, ranks, np.array([True, False, True, True, True, True]))["data_clean"][1:].any()
    assert evidence.decision(state).tolist()[:3] == ["normal", "cannot_tell", "abnormal"]


def test_neighbours_come_from_the_past_of_the_same_coin_and_stay_apart():
    rng, n = np.random.default_rng(0), 4000
    v, minute, coin = rng.normal(0, 1, (n, 6)), np.arange(n) * 15, np.arange(n) % 2
    i, ask = index.Index(v, minute, coin), 40_000
    at, close = i.nearest(v[ask // 15 - 200], ask, 0, 5, 96)
    c = config.load("evidence")["similar"]
    assert len(at) == 5 and (coin[at] == 0).all() and (minute[at] <= ask - 96 - c["gap_minutes"]).all() and (np.diff(close) <= 0).all()
    assert min(abs(a - b) for k, a in enumerate(minute[at]) for b in minute[at][k + 1:]) >= c["apart_minutes"]
    v2 = v.copy()
    v2[ask // 15:] = 0                                                                            # later stretches cannot change the answer (the scaling aside)
    j = index.Index(v2, minute, coin)
    j.mean, j.std = i.mean, i.std
    j.v = j._scaled(v2)
    assert np.array_equal(j.nearest(v[ask // 15 - 200], ask, 0, 5, 96)[0], at)
    assert len(i.nearest(v[0], 60, 0, 5, 96)[0]) == 0


def test_versions_switch_and_go_back(tmp_path, monkeypatch):
    from c03.engine import registry
    monkeypatch.setenv("C03_DATA_DIR", str(tmp_path))
    for k, name in enumerate(("a", "b")):
        (bundle.root() / name).mkdir(parents=True)
        bundle.write_json(bundle.root() / name, "manifest.json", {"version": name, "trained_until": f"2024-0{k + 1}-01", "created": "x"})
    assert [v["version"] for v in registry.versions()] == ["a", "b"]
    registry.activate("a", "first")
    with pytest.raises(ValueError):
        registry.rollback()
    registry.activate("b", "better")
    assert registry.rollback("worse alerts") == "a" and registry.state()["version"] == "a" and [h["why"] for h in registry.state()["history"]] == ["first", "better", "worse alerts"]
    with pytest.raises(ValueError):
        registry.activate("c", "missing")

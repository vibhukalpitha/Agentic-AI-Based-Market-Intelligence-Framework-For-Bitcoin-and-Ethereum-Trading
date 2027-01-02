"""Version 2 of the names and of the ALERT level (protocol N2) on made-up moments."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("xgboost")
pytest.importorskip("torch")

from c03.common import config
from c03.engine import version2
from c03.features.trade_features import feature_names
from c03.pattern import gate, namer
from c03.pattern.namer import NONE

F = list(config.load("pattern")["labels"])


def moments(per_class, seed, families=(*F, NONE)):
    """Every family lifts its own two features during the last minutes; "new" lifts two that no family uses."""
    rng, w, family = np.random.default_rng(seed), [], []
    for f in families:
        x = rng.normal(0, 1, (per_class, 96, len(feature_names()))).astype(np.float32)
        j = 2 * F.index(f) if f in F else None
        if j is not None:
            x[:, -8:, j:j + 2] += 5
        elif f == "new":
            x[:, -8:, -2:] += 5
            x[:, -8:, 0:2] += 5                                                 # half of F1 and something nobody knows
        w.append(x)
        family += [f] * per_class
    n = len(family)
    t = pd.DataFrame({"minute": rng.integers(0, 10**6, n), "family": family, "event": [f"e{seed}-{i // 2}" for i in range(n)], "date": [f"2024-01-{1 + i % 25:02d}" for i in range(n)]})
    return namer.describe(np.concatenate(w), t["minute"]), t


def test_strange_moments_lose_their_name_and_known_ones_keep_it():
    x, t = moments(60, 0)
    trees, distance = gate.fit_trees(x, t, False), gate.Distance.fit(x, t)
    known, u = moments(40, 1, F)
    new, _ = moments(60, 2, ["new"])
    refused = lambda v: np.mean([n is None for n in v])
    for strange, limit in ((0, None), (0.1, 0.35)):
        names = gate.names(trees.table(known)[1], known, distance, 0.1, strange)
        right = names == u["family"].to_numpy(object)
        assert right.sum() / sum(n is not None for n in names) > 0.9
        if limit:
            assert refused(names) < limit
    before, after = (refused(gate.names(trees.table(new)[1], new, distance, 0.1, s)) for s in (0, 0.1))
    assert after >= before and after > 0.6


def test_the_distance_keeps_its_error_rate():
    x, t = moments(80, 3)
    y, u = moments(200, 4, F)
    p = gate.Distance.fit(x, t).p_value(y, u["family"].to_numpy(object))
    assert p.min() > 0 and p.max() <= 1 and 0.04 < (p <= 0.1).mean() < 0.18


def test_mixtures_come_from_two_patterns_of_one_day_and_never_from_the_one_left_out():
    x, t = moments(50, 5)
    m, rows = gate.mixtures(x, t)
    assert (rows["family"] == NONE).all() and len(m) > 0 and m.shape[1] == x.shape[1] and set(rows["date"]) <= set(t["date"])
    n = (x.shape[1] - 2) // 6
    i = 0
    a = int(np.flatnonzero((x[:, -2:] == m[i, -2:]).all(axis=1))[0])
    same = (x[a] == m[i])[:-2].reshape(6, n)
    assert (same.all(axis=0) | (~same).any(axis=0)).all() and 0 < same.all(axis=0).sum() < n                          # all six summaries of a feature move together
    seen = []
    keep = gate.mixtures
    try:
        gate.mixtures = lambda x, t: seen.append(set(t["family"])) or keep(x, t)
        gate.fit_trees(x, t, True, F[0])
    finally:
        gate.mixtures = keep
    assert F[0] not in seen[0]


def test_nearest_counts_different_events():
    rows, event = np.array([[0.0], [0.1], [3.0], [5.0]], np.float32), np.array([0, 0, 1, 2])
    assert gate.nearest(np.array([[0.0]], np.float32), rows, event, 2)[0] == pytest.approx(1.5)


def test_burden_counts_months_and_episodes():
    at = pd.date_range("2024-07-01", "2024-09-01", freq="min", tz="UTC", inclusive="left")
    p = np.ones(len(at))
    p[::1000] = 0.001
    t = pd.DataFrame({"ts_utc": at, "p": p, "month": at.strftime("%Y-%m")})
    b = version2.burden({"X": t}, 0.001, False, "2024-07", "2024-07")
    assert b == {"months": 1, "inside": 1, "episodes_per_day": pytest.approx(1.44, abs=0.02)}
    assert version2.levels()[0] == 0.001 and version2.levels()[-1] == 0.0034 and len(version2.levels()) == 25


def test_the_floor_keeps_the_level_up_after_a_long_event():
    from c03.scoring import integrity
    p = np.r_[np.zeros(60), np.ones(200)]
    free, kept = (integrity.adaptive_level(p, 0.003, 0.05, floor=f) for f in (0.0, 0.5))
    assert free[60] == 0 and kept[60] == pytest.approx(0.0015) and kept.min() >= 0.0015 - 1e-12 and free[0] == kept[0] == 0.003


def test_the_floor_of_the_author_is_kept():
    row = lambda a, named, refused: {"alpha": a, "right_of_named": 0.95, "named_and_right": named, "refused": refused}
    rows = [row(1, 0.9, 0.37), row(2, 0.81, 0.55), row(3, 0.82, 0.56), row(4, 0.6, 0.9)]
    assert version2.names_at_floor(rows, 0.8)["alpha"] == 2 and version2.names_at_floor(rows, 0.5)["alpha"] == 4 and version2.names_at_floor(rows, 0.95) is None


def test_a_stored_distance_gives_the_same_answer(tmp_path):
    x, t = moments(30, 0)
    d = gate.Distance.fit(x, t)
    d.save(tmp_path / "d.npz")
    family = t["family"].to_numpy(object)
    assert np.array_equal(gate.Distance.load(tmp_path / "d.npz").p_value(x, family), d.p_value(x, family))

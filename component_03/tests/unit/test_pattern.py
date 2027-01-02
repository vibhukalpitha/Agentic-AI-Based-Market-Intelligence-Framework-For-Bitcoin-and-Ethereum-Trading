import numpy as np
import pandas as pd
import pytest

pytest.importorskip("xgboost")

from c03.common import config
from c03.features.trade_features import feature_names
from c03.pattern import namer, study
from c03.pattern.namer import NONE, Namer

F = list(config.load("pattern")["labels"])


def moments(per_class, seed, shift=5.0):
    """Made-up stretches: every family lifts its own two features during the last minutes."""
    rng, w, family = np.random.default_rng(seed), [], []
    for j, f in enumerate([*F, NONE]):
        x = rng.normal(0, 1, (per_class, 96, len(feature_names()))).astype(np.float32)
        if f != NONE:
            x[:, -8:, 2 * j:2 * j + 2] += shift
        w.append(x)
        family += [f] * per_class
    n = len(family)
    t = pd.DataFrame({"minute": rng.integers(0, 10**6, n), "family": family, "event": [f"e{i // 2}" for i in range(n)], "date": [f"2024-01-{1 + i % 25:02d}" for i in range(n)]})
    return np.concatenate(w), t


@pytest.fixture(scope="module")
def trained():
    w, t = moments(60, 0)
    return study.fit(w, t)


def test_clear_patterns_get_their_name_and_normal_minutes_none(trained):
    w, t = moments(40, 1)
    names, truth = trained.name(namer.describe(w, t["minute"]), 0.1), t["family"].to_numpy(object)
    j = study.judge(names[truth != NONE], truth[truth != NONE])
    assert j["named"] > 0.6 and j["right_of_named"] > 0.95
    assert np.mean([n is not None for n in names[truth == NONE]]) < 0.15


def test_a_pattern_that_was_never_shown_gets_no_name():
    w, t = moments(60, 0)
    less = study.fit(w, t, leave_out=F[2])
    x, u = moments(40, 1)
    strange = (u["family"] == F[2]).to_numpy()
    names = less.name(namer.describe(x[strange], u["minute"][strange]), 0.1)
    assert F[2] not in names and np.mean([n is None for n in names]) > 0.6


def test_error_rate_per_pattern_is_kept(trained):
    w, t = moments(200, 2)
    p = trained.table(namer.describe(w, t["minute"]))[1]
    own = p[np.arange(len(t)), [trained.classes.index(f) for f in t["family"]]]
    assert (own <= 0.1).mean() < 0.17 and p.min() > 0 and p.max() <= 1


def test_without_a_released_level_nothing_gets_a_name():
    names = namer.names_at(np.zeros((3, 7)), None)
    j = study.judge(names, np.array(F[:3], object))
    assert list(names) == [None] * 3 and (j["named"], j["right_of_named"], j["named_and_right"]) == (0, None, 0)


def test_a_name_needs_exactly_one_pattern_to_be_left():
    v = np.zeros((4, 7))
    v[0, 1] = v[1, 1] = v[1, 2] = v[3, 6] = 0.5
    assert namer.names_at(v, 0.1).tolist() == [F[1], None, None, None]
    assert namer.label(None) == "No clear match" and namer.label(F[1]) == "Wash-trading-like pattern" and all("-like" in namer.label(f) for f in F)


def test_saved_namer_gives_the_same_names(trained, tmp_path):
    x = namer.describe(*[(w, t["minute"]) for w, t in [moments(5, 3)]][0])
    trained.save(tmp_path, {})
    np.testing.assert_allclose(Namer.load(tmp_path).table(x)[1], trained.table(x)[1])


def test_only_the_last_hour_and_the_hour_of_the_day_count():
    w, _ = moments(1, 4)
    a = namer.describe(w, np.zeros(len(w), int))
    w[:, :-60] = 99
    np.testing.assert_array_equal(a, namer.describe(w, np.full(len(w), 1440)))
    assert not np.allclose(a, namer.describe(w, np.full(len(w), 700)))


def test_error_rate_is_chosen_by_the_written_rule():
    truth, v = np.array([F[0]] * 10, object), np.zeros((10, 7))
    v[:, 0], v[:2, 1] = 0.3, 0.15                                     # at 0.05 and 0.1 two alerts cannot be told apart, at 0.2 all are named
    assert study.choose(v, truth)[0] == 0.2
    v[:, 1] = 0.0
    assert study.choose(v, truth)[0] == 0.05                          # equal: the smaller one
    v[:, 0], v[:, 1] = 0, 0.3
    assert study.choose(v, truth)[0] is None


def test_asked_minute_is_the_first_of_the_rarest_alert_minutes():
    assert namer.asked_minute([0.5, 0.002, 0.001, np.nan, 0.001, 0.0001], [False, True, True, True, True, False]) == 2


def test_whole_days_stay_in_one_part():
    dates = np.array([f"2024-02-{1 + i % 20:02d}" for i in range(400)])
    fold = namer.day_folds(dates, 5)
    assert set(fold) == set(range(5)) and all(len(set(fold[dates == d])) == 1 for d in set(dates))

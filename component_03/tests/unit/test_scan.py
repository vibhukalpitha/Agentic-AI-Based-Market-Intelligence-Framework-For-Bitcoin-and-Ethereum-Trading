import numpy as np
import pytest

from c03.models.scan import STATISTICS, Scan


@pytest.fixture(scope="module")
def market():
    """Windows of six features that usually move together."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(12_000, 70, 1)) + 0.3 * rng.normal(size=(12_000, 70, 6))
    m = Scan()
    m.fit(x[:10_000].astype(np.float32))
    return m, x[10_000:]


def test_each_statistic_sees_its_own_kind(market):
    m, x = market
    changed = {n: x.copy() for n in STATISTICS}
    changed["relations"][:, -1, 0] *= -1                   # one feature goes the other way
    changed["size"][:, -1] *= 6                            # everything is larger
    changed["drift"][:, -20:, 2] += 0.9                    # small, but for 20 minutes
    changed["change"][:, -10:] += np.array([0.8, -0.8, 0.8, -0.8, 0.8, -0.8])
    for n, y in changed.items():
        assert np.median(m.parts(y)[n]) > np.median(m.parts(x)[n]) + 0.5, n


def test_usual_minutes_are_rarely_high_and_the_score_is_the_largest_rank(market):
    m, x = market
    p, s = m.parts(x), m.score(x)
    np.testing.assert_array_equal(s, np.max([p[n] for n in STATISTICS], axis=0))
    assert (s > 3).mean() <= 4 * 0.001 * 3                 # four statistics, each above 3 in one of 1000 minutes


def test_scan_loads_again_and_can_score_nothing(market, tmp_path):
    m, x = market
    m.save(tmp_path)
    np.testing.assert_allclose(Scan.load(tmp_path).score(x[:200]), m.score(x[:200]), atol=1e-9)
    assert len(m.score(x[:0])) == 0

import numpy as np
import pandas as pd
import pytest

from c03.scoring import fusion, integrity


def slow_p(s, w, need):
    out = np.full(len(s), np.nan)
    for i in range(len(s)):
        past = s[max(i - w, 0):i]
        past = past[~np.isnan(past)]
        if not np.isnan(s[i]) and len(past) >= need:
            out[i] = (1 + (past >= s[i]).sum()) / (1 + len(past))
    return out


def test_p_values_match_a_slow_loop():
    rng = np.random.default_rng(0)
    s = rng.normal(size=900).round(1)                       # rounding makes ties
    s[rng.random(900) < 0.1] = np.nan
    np.testing.assert_allclose(integrity.p_values(s, 200, 0.5), slow_p(s, 200, 100))


def test_p_values_do_not_see_the_future():
    s = np.random.default_rng(1).normal(size=600)
    later = s.copy()
    later[400:] = 99
    np.testing.assert_array_equal(integrity.p_values(s, 100)[:400], integrity.p_values(later, 100)[:400])


def test_p_values_are_uniform_on_normal_minutes():
    p = integrity.p_values(np.random.default_rng(2).normal(size=60_000), 2000)
    assert np.nanmean(p <= 0.01) == pytest.approx(0.01, rel=0.15)


def test_tail_rank_is_the_share_of_normal_minutes_and_keeps_rising():
    normal = np.random.default_rng(3).exponential(size=50_000)
    r = fusion.TailRank.fit(normal)
    for q in (0.5, 0.1, 0.01, 0.001):
        assert r([np.quantile(normal, 1 - q)])[0] == pytest.approx(-np.log10(q), abs=0.03)
    top = r([normal.max(), normal.max() + 1, normal.max() + 1e6, np.nan])
    assert top[0] < top[1] <= top[2] == pytest.approx(top[0] + 1) and np.isnan(top[3])
    assert (np.diff(r(np.linspace(-1, 30, 5000))) >= 0).all()
    np.testing.assert_array_equal(fusion.TailRank(**r.to_dict())(normal[:100]), r(normal[:100]))
    many_ties = fusion.TailRank.fit(np.r_[np.zeros(900), np.ones(100)])
    assert many_ties([0.0, 1.0]) == pytest.approx([0, 1])


def test_stacker_never_gives_a_negative_weight_and_ignores_event_length():
    rng, n = np.random.default_rng(4), 4000
    event = np.array([None] * n, dtype=object)
    event[:300], event[300:310] = "long", "short"
    y = event != None  # noqa: E711
    ranks = {"good": rng.exponential(size=n) + 2 * y, "bad": rng.exponential(size=n) - 0.3 * y}
    w = fusion.fit_stacker(ranks, ["good", "bad"], event, 0.2)
    assert w["good"] == pytest.approx(1) and w["bad"] == pytest.approx(0, abs=1e-6)
    share = pd.Series(fusion.event_weights(event, 0.2)).groupby(pd.Series(event, dtype=object).fillna("none")).sum()
    assert share["long"] == pytest.approx(0.1) and share["short"] == pytest.approx(0.1) and share["none"] == pytest.approx(0.8)


def test_display_score_has_the_agreed_points():
    s = integrity.display_score([1, 0.01, 0.003, 1 / 10081, np.nan, 0.5], alert=0.003, watch=0.01)
    np.testing.assert_allclose(s[:4], [100, 70, 40, 0], atol=1e-9)
    assert np.isnan(s[4]) and 70 < s[5] < 100


def test_states_and_episodes():
    assert integrity.states([0.5, 0.01, 0.001, np.nan], 0.003, 0.01).tolist() == ["NORMAL", "WATCH", "ALERT", "NO_DATA"]
    alert = np.zeros(40, bool)
    alert[[3, 4, 9, 20]] = True
    assert integrity.episodes(alert, 5) == [(3, 9), (20, 20)] and integrity.episodes(alert[:3], 5) == []


def test_budget_level_keeps_the_budget():
    p = [np.random.default_rng(k).random(20 * 1440) for k in (0, 1)]
    level = integrity.budget_level(p, 2, 5)
    count = lambda x: sum(len(integrity.episodes(q <= x, 5)) for q in p)
    assert count(level) <= 80 < count(level + 0.0001) and 0.0008 < level < 0.002


def test_adaptive_level_brings_the_rate_back_after_a_shift():
    p = np.random.default_rng(5).random(200_000) ** 1.4                    # small p-values too often
    level = integrity.adaptive_level(p, 0.01, 0.05)
    assert (p <= 0.01).mean() > 0.03 and (p <= level)[50_000:].mean() == pytest.approx(0.01, rel=0.2)
    changed = p.copy()
    changed[1000:] = 0
    np.testing.assert_array_equal(integrity.adaptive_level(changed, 0.01, 0.05)[:1001], level[:1001])      # past minutes only


def test_pot_threshold_on_a_known_tail():
    s = np.random.default_rng(6).exponential(size=200_000)
    assert integrity.pot_threshold(s, 0.001) == pytest.approx(-np.log(0.001), rel=0.05)

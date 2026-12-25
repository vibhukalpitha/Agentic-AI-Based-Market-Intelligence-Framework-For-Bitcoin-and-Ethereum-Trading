import numpy as np
import pandas as pd
import pytest

from c03.models import evaluate


def test_episodes_join_close_alerts():
    assert evaluate.episodes([], 5) == 0
    assert evaluate.episodes([1, 2, 7, 13], 5) == 2          # 7 is 5 after 2, 13 is 6 after 7


@pytest.mark.parametrize("budget", [1, 2, 4])
def test_threshold_uses_the_budget_and_not_more(budget):
    rng = np.random.default_rng(0)
    s, pos = rng.normal(size=14_400), np.arange(14_400)
    limit = evaluate.threshold(s, pos, 10, budget, 5)
    assert evaluate.episodes(pos[s > limit], 5) <= 10 * budget
    lower = np.sort(s[s < limit])[-5]
    assert evaluate.episodes(pos[s > lower], 5) > 10 * budget


def test_threshold_with_ties_never_breaks_the_budget():
    s = np.r_[np.full(100, 20.0), np.zeros(1340)][np.random.default_rng(1).permutation(1440)]
    limit = evaluate.threshold(s, np.arange(1440), 1, 2, 5)
    assert evaluate.episodes(np.flatnonzero(s > limit), 5) <= 2


def test_detection_counts_event_minutes_and_grace_only():
    ev = pd.DataFrame({"symbol": "BTCUSDT", "date": "d", "start_minute": [100, 200, 300, 400], "end_minute": [110, 210, 310, 410]})
    s = np.zeros(1440)
    s[[99, 103, 211, 312]] = 1                # before, inside, grace, too late
    s[405] = np.nan
    found, delay = evaluate.detected(ev, {("BTCUSDT", "d"): s}, 0.5, 2)
    assert found.tolist() == [True, True, False, False] and delay[:2].tolist() == [3, 11]


def test_day_bootstrap_is_wider_when_days_differ():
    days = np.repeat(np.arange(10), 10)
    same, blocks = np.tile([0, 1], 50), (days % 2).astype(float)
    a, b = evaluate.bootstrap_days(same, days, 500), evaluate.bootstrap_days(blocks, days, 500)
    assert a == [0.5, 0.5] and b[0] < 0.4 < 0.6 < b[1]


def test_threshold_does_not_fall_for_merged_episodes():
    """Half of the day is one long calm block: a limit below it would give few episodes but thousands of alert minutes."""
    rng = np.random.default_rng(2)
    s = np.r_[rng.normal(5, 1, 900), np.full(1980, 0.0)]
    limit = evaluate.threshold(s, np.arange(2880), 2, 2, 5)
    assert (s > limit).sum() < 100

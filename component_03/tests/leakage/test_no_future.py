"""Cutting off or changing the future must not change any earlier value."""
import numpy as np
import pandas as pd
import pytest

from c03.data import barstore
from c03.features import normalise, trade_features
from conftest import DATE, DAY0_MS, make_trades


@pytest.fixture(scope="module")
def bars():
    rng = np.random.default_rng(1)
    t = make_trades(n=30_000)
    t["time"] = np.sort(DAY0_MS + rng.integers(0, 86_400_000, len(t)))
    return barstore.compute_bars(t, DATE, "BTCUSDT")[0]


def pipeline(bars):
    return normalise.normalise(trade_features.compute(bars)).drop(columns="ts_utc")


@pytest.mark.parametrize("cut", [301, 720, 1139])
def test_values_do_not_depend_on_later_minutes(bars, cut, monkeypatch):
    monkeypatch.setenv("C03_CFG__FEATURES__NORMALISATION__WINDOW_MINUTES", "300")
    full = pipeline(bars)
    assert full.iloc[400:].notna().all(axis=1).mean() > 0.9
    pd.testing.assert_frame_equal(pipeline(bars.iloc[:cut]), full.iloc[:cut])
    changed = bars.copy()
    changed.loc[cut:, ["volume", "close", "high"]] *= 3
    pd.testing.assert_frame_equal(pipeline(changed).iloc[:cut], full.iloc[:cut])

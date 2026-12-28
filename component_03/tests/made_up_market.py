"""A small made-up market for the tests of S3 and S4: two coins, a few weeks, planted events, thin coins with a pump."""
import json

import numpy as np
import pandas as pd
import pytest

from c03 import cli
from c03.common import paths
from c03.data import barstore
from c03.synth import injectors, plan

DAYS = pd.date_range("2024-01-01", "2024-01-28").strftime("%Y-%m-%d").tolist()
INJECTED = [("BTCUSDT", "2024-01-09"), ("ETHUSDT", "2024-01-10"), ("BTCUSDT", "2024-01-11"), ("ETHUSDT", "2024-01-12"), ("BTCUSDT", "2024-01-13"),
            ("ETHUSDT", "2024-01-14"), ("BTCUSDT", "2024-01-18"), ("ETHUSDT", "2024-01-20"),
            ("BTCUSDT", "2024-01-26"), ("ETHUSDT", "2024-01-27")]
EXTRA = [("BTCUSDT", "2024-01-15"), ("ETHUSDT", "2024-01-16")]
FAKE_BREAKOUT = [("BTCUSDT", "2024-01-27"), ("ETHUSDT", "2024-01-26")]
PLACEBO = {"A02": 0.02, "A20": 0.2}                                       # on the DEV days of INJECTED
SETTINGS = {
    "C03_CFG__SPLITS__SPLITS": json.dumps({"TRAIN": {"start": "2024-01-02", "end": "2024-01-16"}, "DEV": {"start": "2024-01-17", "end": "2024-01-22"},
                                           "CAL": {"start": "2024-01-23", "end": "2024-01-24"}, "TEST": {"start": "2024-01-25", "end": "2024-01-28"}, "LIVE_T": {"start": "2024-01-29", "end": None}}),
    "C03_CFG__FEATURES__NORMALISATION__WINDOW_MINUTES": "1440",
    "C03_CFG__MODELS__DATA__NORMAL_WINDOWS": "3000", "C03_CFG__MODELS__DATA__AUTOENCODER_WINDOWS": "4000",
    "C03_CFG__EXTENSION__TRAIN_DAYS": "2", "C03_CFG__MODELS__WINDOW_CANDIDATES": "[5]", "C03_CFG__MODELS__SEEDS": "[0, 1]", "C03_CFG__MODELS__LEARNING_CURVE": "[0.5]",
    "C03_CFG__MODELS__AUTOENCODER__EPOCHS": "2", "C03_CFG__MODELS__TRANSFORMER__EPOCHS": "2", "C03_CFG__MODELS__TRANSFORMER__WIDTH": "16",
    "C03_CFG__MODELS__XGBOOST__N_ESTIMATORS": "20", "C03_CFG__MODELS__ISOLATION_FOREST__TREES": "20",
    "C03_CFG__SCORING__REFERENCE_DAYS": "1", "C03_CFG__SCORING__RANK_REFERENCE": "5000", "C03_CFG__UNSEEN__SEEDS": "[0]", "C03_CFG__UNSEEN__XGBOOST_STRETCHES": "10000", "C03_CFG__UNSEEN__SEQUENCE_TRANSFORMER__STEPS": "60",
    "C03_CFG__UNSEEN__SEQUENCE_TRANSFORMER__BATCH": '{"normal": 32, "events": 16, "small_coins": 8}', "C03_CFG__UNSEEN__SEQUENCE_TRANSFORMER__WIDTH": "16", "C03_CFG__UNSEEN__SEQUENCE_TRANSFORMER__LAYERS": "1",
    "C03_CFG__RELATIONS__COMOVEMENT__WINDOWS": "5000", "C03_CFG__RELATIONS__FEATURE_GRAPH__SEEDS": "[0]", "C03_CFG__RELATIONS__FEATURE_GRAPH__STEPS": "30", "C03_CFG__RELATIONS__FEATURE_GRAPH__BATCH": "16",
    "C03_CFG__SCAN__WINDOWS": "4000", "C03_CFG__REFRESH__EVERY": "4", "C03_CFG__REFRESH__RECENT_DAYS": "3", "C03_CFG__REFRESH__STEPS": "10",
    "C03_CFG__MODELS__OUT_OF_FOLD__FOLDS": "2", "C03_CFG__MODELS__OUT_OF_FOLD__CLEAN_WINDOWS": "1000", "C03_CFG__MODELS__EVALUATION__BOOTSTRAP": "50",
}
FAMILIES = ["F2_wash", "F3_rush_burst", "F4_sweep", "F6_drift"]


def one_day(symbol, date, seed):
    rng, n = np.random.default_rng(seed), 9000
    unit = barstore.LARGE_TIERS[symbol][0]
    price = np.round(3000 * np.exp(np.cumsum(rng.normal(0, 1e-5, n))), 2)
    qty = np.round(rng.lognormal(np.log(unit) - 2, 1.2, n), 4) + 0.0001
    day0 = int(pd.Timestamp(date, tz="UTC").timestamp() * 1000)
    return pd.DataFrame({"id": np.arange(n), "price": price, "qty": np.round(qty, 4), "quote_qty": price * qty,
                         "time": np.sort(day0 + rng.integers(0, 86_400_000, n)), "is_buyer_maker": rng.random(n) < 0.5})


def pump_files(folder):
    """Thin coins, each with a planted burst at the announced minute: two for training, three for the rehearsal."""
    folder.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range("2019-08-01", periods=8).strftime("%Y-%m-%d")
    for k, name in enumerate(["realism_C0BTC", "realism_C1BTC", "realism_C2BTC", "calibration_C0BTC", "calibration_C9BTC"]):
        parts = []
        for i, d in enumerate(dates):
            t = one_day("BTCUSDT", d, [i, k, 5]).iloc[::6]                          # a thin coin: many minutes without a trade
            if i == 7:
                m = (t.time // 60_000 % 1440).between(1000, 1003)
                t = pd.concat([t, *[t[m].assign(qty=lambda x: x.qty * 50, quote_qty=lambda x: x.quote_qty * 50, price=lambda x: x.price * 1.05)] * 30]).sort_values("time")
                t["id"] = np.arange(len(t))
            parts.append(barstore.compute_bars(t.reset_index(drop=True), d, "BTCUSDT", (1.0, 2.0, 3.0))[0])
        pd.concat(parts, ignore_index=True).to_parquet(folder / f"{name}_2019-08-08_1000.parquet")
    (folder / "v2_holdout_XBTC_2020-01-01_0100.parquet").write_bytes(b"not read")


def plant(base, stamp, trades, symbol, date, rows):
    mixed, table = injectors.inject(trades, date, symbol, rows)
    barstore.write_parquet_atomic(barstore.compute_bars(mixed, date, symbol)[0], str(base / "bars_1m" / symbol / "2024" / f"{symbol}_{date}.parquet"), {"synth_config": stamp})
    barstore.write_parquet_atomic(table, str(base / "events" / f"{symbol}_{date}.parquet"), {"synth_config": stamp})


def build(root):
    """Bars, events and features of the whole market in `root`."""
    with pytest.MonkeyPatch.context() as mp:
        for k, v in {**SETTINGS, "C03_DATA_DIR": str(root)}.items():
            mp.setenv(k, v)
        store = root / "barstore_v2"
        for s in ("BTCUSDT", "ETHUSDT"):
            for i, d in enumerate(DAYS):
                trades = one_day(s, d, [i, len(s), ord(s[0])])
                barstore.write_parquet_atomic(barstore.compute_bars(trades, d, s)[0], barstore.paths(store, s, d)[0], {})
                if (s, d) in INJECTED + EXTRA:
                    split, extra = "TRAIN" if d < "2024-01-17" else "DEV" if d < "2024-01-23" else "TEST", (s, d) in EXTRA
                    for v in "A" if extra else "AB":
                        name = f"EXTRA-{i:03d}" if extra else f"{s}{d}"
                        rows = pd.DataFrame([{"event_id": f"{name}-{j}-{v}", "split": split, "symbol": s, "date": d, "version": v, "family": f, "level": "strong",
                                              "start_minute": 200 + 300 * j, "seed": [i, j, ord(v)]} for j, f in enumerate(FAMILIES)])
                        plant(paths.injected_dir(extra) / v, plan.settings_hash(extra), trades, s, d, rows)
                        if split == "DEV" and v == "A":
                            for w, strength in PLACEBO.items():
                                plant(paths.injected_dir("placebo") / w, plan.settings_hash("placebo"), trades, s, d, rows.assign(version=w, strength=strength))
                if (s, d) in FAKE_BREAKOUT:
                    for v in "AB":
                        rows = pd.DataFrame([{"event_id": f"F8{s}{d}-{j}-{v}", "split": "TEST", "symbol": s, "date": d, "version": v, "family": plan.FAKE_BREAKOUT, "level": "strong",
                                              "start_minute": 200 + 300 * j, "seed": [i, j, ord(v)]} for j in range(4)])
                        plant(paths.injected_dir("fake_breakout") / v, plan.settings_hash("fake_breakout"), trades, s, d, rows)
        pump_files(paths.injected_dir() / "pumps")
        assert cli.main(["features", "history"]) == 0 and cli.main(["features", "injected"]) == 0

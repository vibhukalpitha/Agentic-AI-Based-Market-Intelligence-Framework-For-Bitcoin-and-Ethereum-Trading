import json
import os
import zipfile

import numpy as np
import pandas as pd
import pytest

DATE = "2024-05-01"
DAY0_MS = int(pd.Timestamp(DATE, tz="UTC").timestamp() * 1000)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    """Tests never see the user's own C03_* settings or .env file."""
    for name in list(os.environ):
        if name.startswith("C03_"):
            monkeypatch.delenv(name)
    monkeypatch.setattr("c03.common.paths.load_env_file", lambda path=None: None)


def make_trades(symbol="BTCUSDT", n=4000, seed=0, first_id=1000):
    """Random trades in a few busy minutes, with bursts, repeated sizes and equal timestamps."""
    rng = np.random.default_rng(seed)
    unit = {"BTCUSDT": 0.1, "ETHUSDT": 2.0}[symbol]
    minutes = rng.choice([0, 1, 2, 7, 600, 1438, 1439], n)
    ms = np.where(rng.random(n) < 0.3, rng.integers(0, 40, n) * 25, rng.integers(0, 60_000, n))
    time = np.sort(DAY0_MS + minutes * 60_000 + ms)
    price = np.round(60_000 + np.cumsum(rng.choice([-0.5, 0, 0, 0.5], n)), 2)
    sizes = unit * np.array([0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20])
    qty = np.round(np.where(rng.random(n) < 0.5, rng.choice(sizes, n), rng.exponential(unit, n) + 1e-5), 8)
    return pd.DataFrame({"id": first_id + np.arange(n), "price": price, "qty": qty, "quote_qty": price * qty,
                         "time": time, "is_buyer_maker": rng.random(n) < 0.5})


def make_klines(trades):
    """The 1m klines Binance would publish for these trades."""
    rows = []
    for m in range(1440):
        start = DAY0_MS + m * 60_000
        g = trades[(trades.time >= start) & (trades.time < start + 60_000)]
        p = g.price if len(g) else pd.Series([0.0])
        rows.append([start, p.iloc[0], p.max(), p.min(), p.iloc[-1], g.qty.sum(), start + 59_999, g.quote_qty.sum(), len(g), 0, 0, 0])
    return pd.DataFrame(rows)


def write_zip(df, path, header=False):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(path.stem + ".csv", df.to_csv(index=False, header=header))
    return path


@pytest.fixture(scope="session")
def market(tmp_path_factory):
    import made_up_market
    root = tmp_path_factory.mktemp("market")
    made_up_market.build(root)
    return root


@pytest.fixture
def small(market, monkeypatch):
    import made_up_market
    for k, v in {**made_up_market.SETTINGS, "C03_DATA_DIR": str(market)}.items():
        monkeypatch.setenv(k, v)
    return market


@pytest.fixture
def frozen(small):
    """The made-up market with all detectors trained and the score frozen on DEV."""
    pytest.importorskip("torch")
    pytest.importorskip("xgboost")
    from c03 import cli
    from c03.scoring import run
    if not (run.folder() / "frozen.json").exists():
        assert cli.main(["models", "train"]) == 0 and cli.main(["models", "unseen"]) == 0 and cli.main(["models", "relations"]) == 0 and cli.main(["models", "scan"]) == 0 and cli.main(["score", "dev"]) == 0
    return json.loads((run.folder() / "frozen.json").read_text())

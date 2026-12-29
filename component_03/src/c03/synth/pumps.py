"""Real pump-and-dump events (Sapienza list, Binance only): download, bars, and the F1 calibration."""
import io

import numpy as np
import pandas as pd

from c03.common import config
from c03.data import barstore

LARGE_QUANTILES = [0.95, 0.99, 0.997]


def select(table, period, hold_out=False):
    """Unique Binance events of one period. The V2 hold-out opens only for `validate open` (protocol V2)."""
    if period not in ("calibration", "realism") and not (hold_out and period == "v2_holdout"):
        raise ValueError("only the calibration and realism periods may be used; the hold-out belongs to protocol V2")
    cfg = config.load("synth")["pump_events"]
    t = table[table["exchange"].str.lower().str.strip() == cfg["exchange"]].drop_duplicates(["symbol", "date", "hour"])
    t = t[(t["date"] >= cfg[period]["start"]) & (t["date"] <= (cfg[period]["end"] or "9999"))]
    h = t["hour"].str.split(":", expand=True).astype(int)
    return t.assign(announced_minute=h[0] * 60 + h[1], pair=t["symbol"] + "BTC", period=period).reset_index(drop=True)


def load_hold_out():
    """The pumps from 2020 onward. Called by `validate open` only."""
    return select(_table(), "v2_holdout", hold_out=True)


def load_events():
    table = _table()
    return pd.concat([select(table, "calibration"), select(table, "realism")], ignore_index=True)


def _table():
    import requests
    cfg = config.load("synth")["pump_events"]
    r = requests.get(f"https://raw.githubusercontent.com/{cfg['source']}/{cfg['commit']}/pump_telegram.csv", timeout=60)
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text))


def event_bars(days, pair):
    """{date: trades} for the event day and the days before it -> consecutive minutes. Size tiers come from the earlier days only."""
    dates = sorted(days)
    sizes = np.concatenate([days[d]["qty"].to_numpy() for d in dates[:-1]])
    tiers = tuple(np.quantile(sizes, LARGE_QUANTILES))
    return pd.concat([barstore.compute_bars(days[d], d, pair, tiers)[0] for d in dates], ignore_index=True)


def start_minute(day_bars, announced):
    """First minute around the announcement with more than 10 x the average volume of the 3 hours before."""
    v = day_bars["volume"].to_numpy()
    usual = v[max(announced - 180, 0):max(announced - 5, 1)].mean()
    lo = max(announced - 5, 0)
    hit = np.flatnonzero(v[lo:announced + 30] > 10 * usual)
    return lo + int(hit[0]) if usual > 0 and len(hit) else announced


def measure(trades, announced):
    """Size of one real pump in the units of configs/synth.yaml (z against the earlier minutes of the same day)."""
    t = trades.assign(m=(barstore.to_ms(trades["time"]) // 60_000) % 1440)
    g = t.groupby("m").agg(v=("quote_qty", "sum"), n=("id", "size"), close=("price", "last"))
    pre, near = g[g.index < announced - 5], g[(g.index >= announced - 5) & (g.index < announced + 15)]
    if len(pre) < 60 or near.empty:
        return None

    def z(col, floor):
        x = np.log(pre[col])
        med = np.median(x)
        return (np.log(near[col].max()) - med) / max(1.4826 * np.median(np.abs(x - med)), floor)

    close = pre["close"].reindex(range(announced - 5)).ffill()
    window = t[(t.m >= announced - 5) & (t.m < announced + 15)]
    top = window["price"].idxmax()
    gain = np.log(window["price"].loc[top] / pre["close"].iloc[-1])
    up = window.loc[:top]
    return {"volume_z": z("v", 0.1), "trades_z": z("n", 0.3), "volume_multiple": near["v"].max() / pre["v"].median(),
            "trades_multiple": near["n"].max() / pre["n"].median(), "price_z": gain / np.log(close).diff().std(),
            "buy_share_up": up.loc[~up["is_buyer_maker"], "quote_qty"].sum() / up["quote_qty"].sum()}

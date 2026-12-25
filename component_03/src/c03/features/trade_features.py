"""Per-minute trade features from Bar Store minutes. Every feature uses the current and earlier minutes only."""
import numpy as np
import pandas as pd

from c03.common import config

COLUMNS = ["ts_utc", "has_trades", "open", "high", "low", "close", "vwap", "volume", "signed_volume", "n_trades", "n_buy_trades",
           "n_sell_trades", "lg1_vol", "lg1_buy_vol", "vol_small", "buy_vol_small", "rv_trade", "rv_1s", "max_abs_ret_1s",
           "std_trades_per_sec", "top_sec_share", "zero_gap_share", "n_side_switches", "max_buy_run", "max_sell_run",
           "max_same_qty_count", "same_qty_share"]


def feature_groups():
    return {g: f for g, f in config.load("features")["groups"].items() if f}


def feature_names():
    return [f for features in feature_groups().values() for f in features]


def _imbalance(buy, total):
    """(buy - sell) / total, 0 when there was no such trade."""
    return np.where(total > 0, (2 * buy - total) / np.where(total > 0, total, 1), 0.0)


def compute(bars):
    """Consecutive minutes in, one row of raw features per minute out. Minutes without trades are NaN."""
    ts = bars["ts_utc"]
    if len(ts) > 1 and not (ts.diff().iloc[1:] == pd.Timedelta(minutes=1)).all():
        raise ValueError("bars must be consecutive minutes")
    b = {c: bars[c].to_numpy(dtype=float) for c in COLUMNS if c != "ts_utc"}
    n, vol, log_close = b["n_trades"], b["volume"], np.log(b["close"])
    k = config.load("features")["acceleration_minutes"]
    with np.errstate(invalid="ignore", divide="ignore"):
        active = pd.Series(vol).where(n > 0).dropna()
        past = active.shift(1).rolling(k, min_periods=k).mean().reindex(range(len(vol))).to_numpy()      # last k minutes with trades
        last_close = pd.Series(log_close).ffill().shift(1).to_numpy()
        f = {
            "flow_imbalance": b["signed_volume"] / vol,
            "count_imbalance": (b["n_buy_trades"] - b["n_sell_trades"]) / n,
            "large_imbalance": _imbalance(b["lg1_buy_vol"], b["lg1_vol"]),
            "small_imbalance": _imbalance(b["buy_vol_small"], b["vol_small"]),
            "longest_run_share": np.maximum(b["max_buy_run"], b["max_sell_run"]) / n,
            "side_switch_rate": np.where(n > 1, b["n_side_switches"] / np.maximum(n - 1, 1), 0.0),
            "log_volume": np.log(vol),
            "log_trades": np.log(n),
            "volume_acceleration": np.log(vol / past),
            "log_mean_size": np.log(vol / n),
            "large_share": b["lg1_vol"] / vol,
            "burst_cv": b["std_trades_per_sec"] / (n / 60),
            "top_second_share": b["top_sec_share"],
            "same_size_share": b["same_qty_share"],
            "top_size_share": b["max_same_qty_count"] / n,
            "zero_gap_share": np.where(n > 1, b["zero_gap_share"], 0.0),
            "ret_1m": log_close - last_close,
            "range_1m": np.log(b["high"] / b["low"]),
            "rv_trade": np.sqrt(b["rv_trade"]),
            "rv_1s": np.sqrt(b["rv_1s"]),
            "max_move_1s": b["max_abs_ret_1s"],
            "close_vwap_gap": np.log(b["close"] / b["vwap"]),
        }
    out = pd.DataFrame(f)[feature_names()].replace([np.inf, -np.inf], np.nan)
    out[b["has_trades"] == 0] = np.nan
    out.insert(0, "ts_utc", ts.to_numpy())
    return out

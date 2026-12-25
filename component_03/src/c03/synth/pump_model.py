"""F1 pump-and-dump, learned from the real Binance pumps of the calibration period.

A template is the trade tape of one real pump in coin-free units: time since the start, log price since the
start, side, and size as a z-score of the coin's usual log size. Version A replays a template.
Version B builds a new tape: arrivals, price path and sides from a small parametric model whose numbers are
measured on the real pumps, sizes drawn in random order from another real pump.
"""
import numpy as np
import pandas as pd

from c03.data import barstore
from c03.synth import pumps

MIN = 60_000_000          # microseconds
MAX_MINUTES = 10


def make_template(trades, date, announced):
    """One real pump day -> (tape, summary), or None when the coin traded too little."""
    size = pumps.measure(trades, announced)
    if size is None or not size["price_z"] > 0:
        return None
    day0 = int(pd.Timestamp(date, tz="UTC").timestamp()) * 1_000_000
    t = barstore.to_us(trades["time"]) - day0
    v = pd.DataFrame({"volume": np.bincount(np.clip(t // MIN, 0, 1439), weights=trades["qty"], minlength=1440)})
    start = pumps.start_minute(v, announced)
    before, tape = t < start * MIN, (t >= start * MIN) & (t < (start + 2 * MAX_MINUTES) * MIN)
    if before.sum() < 50 or tape.sum() < 50:
        return None
    logq = np.log(trades["qty"].to_numpy()[before])
    p0 = trades["price"].to_numpy()[before][-1]
    out = pd.DataFrame({"t": t[tape] - start * MIN, "lp": np.log(trades["price"].to_numpy()[tape] / p0),
                        "zq": (np.log(trades["qty"].to_numpy()[tape]) - logq.mean()) / logq.std(), "buy": ~trades["is_buyer_maker"].to_numpy(bool)[tape]})
    out = out.sort_values("t", kind="stable")
    top = out.t.iloc[int(out.lp.to_numpy()[out.t < MAX_MINUTES * MIN].argmax())]
    minutes = int(np.clip(2 * (top // MIN + 1), 2, MAX_MINUTES))
    out = out[out.t < minutes * MIN].reset_index(drop=True)
    if len(out) < 50 or out.lp.max() <= 0:
        return None
    return out, {"minutes": minutes, "top_us": int(top), "gain": float(out.lp.max()), **size}


class PumpModel:
    def __init__(self, tapes, summary):
        """tapes: columns template, t, lp, zq, buy. summary: one row per template."""
        self.summary = summary.set_index("template")
        self.tapes = {k: g for k, g in tapes.groupby("template")}
        self.ids = sorted(self.tapes)
        self.fit = self._fit()
        self.largest = self.summary[["trades_multiple", "volume_multiple"]].quantile(0.95)      # limit for `natural` strength

    @classmethod
    def load(cls, folder):
        return cls(pd.read_parquet(folder / "pump_tapes.parquet"), pd.read_parquet(folder / "pump_summary.parquet"))

    def _fit(self):
        """Median over templates of each number the parametric version needs."""
        rows = []
        for k in self.ids:
            g, s = self.tapes[k], self.summary.loc[k]
            t, lp = g.t.to_numpy() / MIN, g.lp.to_numpy()
            top = max(s.top_us / MIN, 0.02)
            up = t <= top
            path = np.interp(t, [0, top], [0, s.gain])
            smooth = pd.Series(lp).rolling(25, center=True, min_periods=1).median().to_numpy()
            rows.append({"half_time": np.median(t) / s.minutes, "price_half": t[up][np.argmax(lp[up] >= s.gain / 2)] / top, "bounce": np.std(lp - smooth) / s.gain,
                         "first_jump": np.clip(lp[: max(len(lp) // 50, 1)].max() / s.gain, 0, 1), "fills_per_order": len(g) / g.t.nunique(),
                         "buy_up": g.buy[up].mean(), "buy_down": g.buy[~up].mean() if (~up).any() else np.nan,
                         "kept": np.clip(lp[-20:].mean() / s.gain, 0, 1), "top_share": top / s.minutes})
        self.table = pd.DataFrame(rows)
        return self.table.median()

    def draw(self, version, rng, strength):
        """(times, log price, z of log size, side, minutes, strength). strength None = that of a random real pump."""
        s = self.summary.loc[self.ids[rng.integers(len(self.ids))]]
        own = {k: float(s[k]) for k in ("price_z", "trades_z")}
        strength = strength or own
        if version == "A":
            g = self.tapes[s.name]
            return g.t.to_numpy(), g.lp.to_numpy() / s.gain, g.zq.to_numpy(), g.buy.to_numpy(bool), int(s.minutes), strength
        f, minutes, n = self.table.iloc[rng.integers(len(self.table))], int(s.minutes), 3000
        k = max(int(n / max(f.fills_per_order, 1)), 10)
        at = np.sort(rng.exponential(max(f.half_time, 0.02) / np.log(2), k) % 1.0)            # share of the event, decaying
        top = float(np.clip(f.top_share, 0.02, 0.9))
        shape = np.log(0.5) / np.log(np.clip(f.price_half, 0.02, 0.98))
        rise = f.first_jump + (1 - f.first_jump) * np.minimum(at / top, 1) ** shape
        fall = 1 - (1 - f.kept) * np.clip((at - top) / (1 - top), 0, 1) ** 0.5
        order = np.sort(rng.integers(0, k, n))
        side = rng.random(k) < np.where(at <= top, f.buy_up, np.nan_to_num(f.buy_down, nan=0.5))
        price = (np.minimum(rise, fall) + f.bounce * rng.standard_t(3, k))[order]
        sizes = rng.choice(self.tapes[self.ids[rng.integers(len(self.ids))]].zq.to_numpy(), n)       # of another pump, in random order
        return (at[order] * minutes * MIN).astype(np.int64), price, sizes, side[order], minutes, strength


def resample(tape, n, rng):
    """Change the number of fills but keep the shape: thin out, or repeat with up to half a second of jitter."""
    t, lp, zq, buy = tape
    if n <= len(t):
        _, order, fills = np.unique(t, return_inverse=True, return_counts=True)      # keep or drop whole orders
        pick = rng.permutation(len(fills))
        keep = np.zeros(len(fills), bool)
        keep[pick[:max(np.searchsorted(np.cumsum(fills[pick]), n), 1)]] = True
        i = np.flatnonzero(keep[order])
        return t[i], lp[i], zq[i], buy[i]
    i = np.sort(np.r_[np.arange(len(t)), rng.integers(0, len(t), n - len(t))])
    _, order = np.unique(t[i], return_inverse=True)
    copy = np.arange(n) - np.searchsorted(i, i)                                 # 0 = the original fill
    jitter = rng.integers(0, 500_000, (order.max() + 1, 8))[order, copy % 8] * (copy > 0)      # copies of one order stay together
    zq = zq[i] + np.where(copy > 0, rng.normal(0, 0.1, n), 0)
    t2 = np.minimum(t[i] + jitter, t.max())
    o = np.argsort(t2, kind="stable")
    return t2[o], lp[i][o], zq[o], buy[i][o]

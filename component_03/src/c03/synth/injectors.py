"""Put synthetic manipulation-like events into the real trades of one day.

Fake fills are added between the real ones and the normal Bar Store code then builds the minutes, so all
features stay consistent with each other. When an event moves the price, the real trades of that period move
with it; the left-over shift fades out after the event.

Version A copies arrival patterns and sizes from random real minutes of the same day.
Version B draws them from a parametric model (clusters of fills, lognormal sizes).
"""
import numpy as np
import pandas as pd

from c03.common import config
from c03.synth.plan import FAKE_BREAKOUT, longest
from c03.synth.pump_model import resample

MS = 1_000              # all times inside this module are microseconds after midnight
MIN = 60_000 * MS


class Day:
    """The real trades of one day and what is usual in it."""

    def __init__(self, trades, date, symbol):
        from c03.data.barstore import to_us
        self.symbol, self.day0 = symbol, int(pd.Timestamp(date, tz="UTC").timestamp()) * 1000 * MS
        self.unit = 1 if trades["time"].iloc[0] > 10**14 else MS          # files are in ms until 2024, then in us
        t = trades.drop_duplicates().assign(t=lambda d: to_us(d["time"]) - self.day0)
        t = t[(t.t >= 0) & (t.t < 1440 * MIN)].sort_values(["t", "id"], kind="stable")
        self.t, self.price, self.qty = t.t.to_numpy(np.int64), t.price.to_numpy(float), t.qty.to_numpy(float)
        self.quote = t.quote_qty.to_numpy(float)
        self.buy = ~t.is_buyer_maker.to_numpy(bool)
        self.first_id = int(t.id.min())
        m = self.t // MIN
        self.edges = np.searchsorted(m, np.arange(1441))
        n = np.diff(self.edges)
        v = np.bincount(m, weights=self.qty, minlength=1440)
        self.n, self.v, has = n, v, n > 0
        self.n_med, self.n_mad = _log_stats(n[has])
        self.v_med, self.v_mad = _log_stats(v[has])
        close = pd.Series(np.where(has, self.price[np.maximum(self.edges[1:] - 1, 0)], np.nan)).ffill()
        self.sigma = float(np.log(close).diff().std())
        self.busy_minutes = np.flatnonzero(n > 1)
        logq = np.log(self.qty)
        self.logq = float(logq.mean()), float(logq.std())
        same = np.diff(self.t) == 0
        self.fills_per_order = 1 / max(1 - same.mean(), 0.05)

    def price_at(self, t):
        return self.price[np.maximum(np.searchsorted(self.t, t, side="right") - 1, 0)]


    def last_levels(self, minutes):
        """Highest and lowest price of the `minutes` before the start of every minute."""
        rows = [(self.price[a:b].max(), self.price[a:b].min()) if b > a else (np.nan, np.nan) for a, b in zip(self.edges, self.edges[1:])]
        high, low = pd.DataFrame(rows).rolling(minutes, min_periods=1).agg({0: "max", 1: "min"}).shift(1).to_numpy().T
        return high, low


def _log_stats(x):
    lx = np.log(x)
    med = np.median(lx)
    return med, 1.4826 * np.median(np.abs(lx - med))


def _target(med, mad, z, cap):
    """Value of a minute that sits z robust deviations above the usual minute, in log scale."""
    return np.exp(med) * min(np.exp(z * mad), cap)


# ------------------------------------------------------------------ arrival times and sizes, versions A and B
def _arrivals(day, version, minute, n, rng):
    """n fills inside one minute: times and sizes before scaling."""
    if n <= 0:
        return np.empty(0, np.int64), np.empty(0)
    if version == "A":
        off, q, total = [], [], 0
        while total < n:
            m = rng.choice(day.busy_minutes)
            s, e = day.edges[m], day.edges[m + 1]
            off.append(day.t[s:e] % MIN)
            q.append(day.qty[s:e])
            total += e - s
        off, q = np.concatenate(off), np.concatenate(q)
        keep = np.sort(rng.permutation(total)[:n])
        off, q = off[keep], q[keep]
    else:
        parents = max(int(round(n / day.fills_per_order)), 1)
        off = rng.integers(0, MIN, parents)[rng.integers(0, parents, n)]
        q = np.exp(rng.normal(*day.logq, n))
    o = np.argsort(off, kind="stable")
    return minute * MIN + off[o], q[o]


def _sides(t, p_buy, rng):
    """Fills of one instant belong to one order, so they share the side."""
    _, order = np.unique(t, return_inverse=True)
    return (rng.random(order.max() + 1 if len(order) else 0) < p_buy)[order]


def _ramp(day, ev, minutes, weights, n_peak, v_peak, p_buy, rng):
    """Extra fills over several minutes; weights = 1 at the peak."""
    ts, qs, bs = [], [], []
    for m, w, p in zip(minutes, weights, p_buy):
        t, q = _arrivals(day, ev.version, m, int(round(n_peak * w)), rng)
        if len(t):
            ts.append(t)
            qs.append(q * (v_peak * w / q.sum()))
            bs.append(_sides(t, p, rng))
    return np.concatenate(ts), np.concatenate(qs), np.concatenate(bs)


# ------------------------------------------------------------------ families: (t, qty, buy, price path, minutes[, own price move])
def _pump(day, ev, s, cfg, rng):
    """See pump_model.py. The level sets price and trade-count z; `natural` keeps the strength of a real pump.

    Volume is not set apart: it follows from the trade count and the sizes, as in a real market.
    """
    strength = None if ev.level == "natural" else {k: s[k][ev.level] for k in ("price_z", "trades_z")}
    *tape, minutes, z = ev.pump_model.draw(ev.version, rng, strength)
    cap_n, cap_v = ev.pump_model.largest if ev.level == "natural" else (cfg["max_multiple"],) * 2
    peak = np.bincount(tape[0] // MIN).max()
    n_peak = max(_target(day.n_med, day.n_mad, z["trades_z"], cap_n) - np.exp(day.n_med), 5)
    t, lp, zq, buy = resample(tape, max(int(round(len(tape[0]) * n_peak / peak)), 10), rng)
    q = np.exp(day.logq[0] + day.logq[1] * zq)
    q *= min(1.0, cap_v * np.exp(day.v_med) / np.bincount(t // MIN, weights=q).max())
    move = lp * z["price_z"] * day.sigma
    last = np.r_[np.flatnonzero(np.diff(t)), len(t) - 1]                          # one price per instant for the real trades
    return ev.start * MIN + t, q, buy, [(0, 0), *zip(t[last] / MIN + 1e-7, move[last])], minutes, move


def _wash(day, ev, s, cfg, rng):
    """Matched buy and sell at the same price, small sizes that avoid round numbers."""
    d = int(rng.choice(s["minutes"]))
    v = _target(day.v_med, day.v_mad, s["volume_z"][ev.level], cfg["max_multiple"]) - np.exp(day.v_med)
    lot, size = cfg["lot"][day.symbol], np.exp(day.v_med - day.n_med)
    pairs = max(int(d * v / size / 2), 1)
    base = ev.start * MIN + rng.integers(0, d * MIN - 200 * MS, pairs)
    if ev.version == "A":         # a few sizes used again and again, both sides equal
        q = rng.choice(size * rng.uniform(0.5, 1.5, 5), pairs)
        t = np.r_[base, base + rng.integers(1, 200, pairs) * MS]
        q, b = np.r_[q, q], np.r_[np.ones(pairs, bool), np.zeros(pairs, bool)]
    else:                         # one side is split in two fills, sizes never repeat on purpose
        q, cut = size * rng.uniform(0.5, 1.5, pairs), rng.uniform(0.2, 0.8, pairs)
        t = np.r_[base, base + 50 * MS, base + 50 * MS]
        q, b = np.r_[q, q * cut, q * (1 - cut)], np.r_[np.ones(pairs, bool), np.zeros(2 * pairs, bool)]
    units = np.maximum(np.rint(q / lot).astype(np.int64), 1)
    units += units % 10 == 0      # last digit never 0: an unrounded size
    return t, units * lot, b, [], d


def _burst(day, ev, s, cfg, rng):
    d = int(rng.choice(s["minutes"]))
    n = max(int(_target(day.n_med, day.n_mad, s["trades_z"][ev.level], cfg["max_multiple"]) - np.exp(day.n_med)), 1)
    lo, hi = s["burst_seconds"]
    side, small = rng.random() < 0.5, day.qty[day.qty <= np.quantile(day.qty, s["size_quantile"])]
    t = []
    for m in range(d):
        length = rng.uniform(lo, hi) * 1000 * MS
        start = (ev.start + m) * MIN + rng.uniform(0, MIN - length)
        u = rng.random(n) if ev.version == "A" else np.minimum(rng.exponential(0.25, n), 0.999)
        t.append((start + u * length).astype(np.int64))
    t = np.concatenate(t)
    q = rng.choice(small, len(t)) if ev.version == "A" else rng.uniform(small.min(), small.max(), len(t))
    return t, q, np.full(len(t), side), [], d


def _sweep(day, ev, s, cfg, rng):
    v = _target(day.v_med, day.v_mad, s["volume_z"][ev.level], cfg["max_multiple"]) - np.exp(day.v_med)
    k, side = int(rng.integers(*s["fills"])), rng.random() < 0.5
    orders = 1 if ev.version == "A" else 3
    at = np.sort(rng.integers(5_000, 40_000, orders) * MS)
    t = ev.start * MIN + np.sort(at[np.arange(k) % orders])
    q = rng.dirichlet(np.ones(k) if ev.version == "A" else np.full(k, 0.3)) * v
    top = (1 if side else -1) * s["price_z"][ev.level] * day.sigma
    a, z = at[0] / MIN, at[-1] / MIN + 1e-4
    return t, q, np.full(k, side), [(a, 0), (z, top), (z + s["fade_minutes"], top * s["kept_impact"])], 1


def _contextual(day, ev, s, cfg, rng):
    d = int(rng.choice(s["minutes"]))
    hours = day.v.reshape(24, 60).sum(axis=1)
    busy = np.argsort(hours)[int(round(s["busy_hour_quantile"][ev.level] * 23))]
    src = busy * 60 + int(rng.integers(0, 60 - d + 1))
    lo, hi = day.edges[src], day.edges[src + d]
    t, q, b = day.t[lo:hi] - src * MIN + ev.start * MIN, day.qty[lo:hi], day.buy[lo:hi]
    if ev.version == "B":         # same activity level, drawn from the parametric model
        n = day.n[src:src + d]
        parts = [_arrivals(day, "B", ev.start + i, int(c), rng) for i, c in enumerate(n)]
        t, raw = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        q, b = raw * q.sum() / raw.sum(), _sides(t, b.mean(), rng)
    return t, q, b, [], d


def _drift(day, ev, s, cfg, rng):
    d, side = int(rng.choice(s["minutes"])), rng.random() < 0.5
    w = np.arange(1, d + 1) / d
    x = s["extra_volume"][ev.level]
    t, q, b = _ramp(day, ev, ev.start + np.arange(d), w, x * np.exp(day.n_med), x * np.exp(day.v_med), [float(side)] * d, rng)
    end = (1 if side else -1) * s["price_z"][ev.level] * day.sigma * np.sqrt(d)
    return t, q, b, [(0, 0), (d, end)], d


def _fake_breakout(day, ev, s, cfg, rng):
    """Push the price just beyond the high or low of the last hour, stay there a moment, then trade back (protocol T1)."""
    push, hold, back = (int(rng.choice(s["minutes"][part])) for part in ("push", "hold", "back"))
    d, high, low = push + hold + back, *(level[ev.start] for level in day.last_levels(s["level_minutes"]))
    now, peak = day.price_at(ev.start * MIN), day.price_at((ev.start + push) * MIN)      # the level is broken whatever the real price does in between
    up = high / now <= now / low
    top = np.log((high if up else low) / peak) + (1 if up else -1) * s["beyond_z"][ev.level] * day.sigma
    v = _target(day.v_med, day.v_mad, s["volume_z"][ev.level], cfg["max_multiple"]) - np.exp(day.v_med)
    w = np.r_[np.arange(1, push + 1) / push, np.full(hold, 0.5), np.arange(back, 0, -1) / back]
    side = s["one_sided"] if up else 1 - s["one_sided"]
    t, q, b = _ramp(day, ev, ev.start + np.arange(d), w, v / np.exp(day.v_med - day.n_med), v, np.r_[np.full(push, side), np.full(hold, 0.5), np.full(back, 1 - side)], rng)
    return t, q, b, [(0, 0), (push, top), (push + hold, top), (d, 0)], d


def _marking_close(day, ev, s, cfg, rng):
    """One-sided trading that grows until a full hour; the price it has made fades afterwards (protocol N2)."""
    d, up = 60 - ev.start % 60, rng.random() < 0.5
    v = _target(day.v_med, day.v_mad, s["volume_z"][ev.level], cfg["max_multiple"]) - np.exp(day.v_med)
    t, q, b = _ramp(day, ev, ev.start + np.arange(d), np.arange(1, d + 1) / d, v / np.exp(day.v_med - day.n_med), v, np.full(d, s["one_sided"] if up else 1 - s["one_sided"]), rng)
    top = (1 if up else -1) * s["price_z"][ev.level] * day.sigma
    return t, q, b, [(0, 0), (d, top), (d + s["fade_minutes"], 0)], d


def _floor_ceiling(day, ev, s, cfg, rng):
    """Every minute much trading against one level that does not give way: most of the real movement is taken out (protocol N2)."""
    d, floor = int(rng.choice(s["minutes"])), rng.random() < 0.5
    v = _target(day.v_med, day.v_mad, s["volume_z"][ev.level], cfg["max_multiple"]) - np.exp(day.v_med)
    t, q, b = _ramp(day, ev, ev.start + np.arange(d), np.ones(d), v / np.exp(day.v_med - day.n_med), v, np.full(d, 1 - s["one_sided"] if floor else s["one_sided"]), rng)
    at = np.arange(0, d + 0.25, 0.25)                                            # sellers hit the floor, buyers the ceiling
    real = np.log(day.price_at(((ev.start + at) * MIN).astype(np.int64)) / day.price_at(ev.start * MIN))
    return t, q, b, list(zip(at, -s["held"] * real)), d


FAMILIES = {"F1_pump_dump": _pump, "F2_wash": _wash, "F3_rush_burst": _burst, "F4_sweep": _sweep, "F5_contextual": _contextual, "F6_drift": _drift, FAKE_BREAKOUT: _fake_breakout,
            "F9_marking_close": _marking_close, "F10_floor_ceiling": _floor_ceiling}


def infer_lot(qty):
    """Smallest step of the trade sizes of a coin."""
    return next((10.0 ** -k for k in range(8) if np.allclose(qty * 10**k, np.rint(qty * 10**k), atol=1e-6)), 1e-8)


class Event:
    def __init__(self, row, start, pump_model):
        self.pump_model = pump_model
        self.version, self.family, self.level, self.start = row.version[0], row.family, row.level, int(start)          # "A02": version A with a small part of the event


def weaken(day, strength, minutes, rng, t, q, buy, path, own):
    """Almost nothing, measured on a usual minute of the day and not on the event: `strength` times its trades and its volume in every
    minute of the event, and a price move of at most `strength` times the usual one-minute move."""
    n, volume = strength * np.exp(day.n_med) * minutes, strength * np.exp(day.v_med) * minutes
    keep = np.sort(rng.permutation(len(t))[:max(int(round(min(n, len(t)))), 1)])
    q = q[keep] * min(1.0, volume / q[keep].sum())
    top = max((abs(y) for _, y in path), default=0.0)
    scale = min(1.0, strength * day.sigma / top) if top else 1.0
    return t[keep], q, buy[keep], [(x, scale * y) for x, y in path], [scale * m[keep] for m in own]


def _quiet_start(day, row, spec, cfg):
    """F5 belongs in a quiet hour: move the event inside its own slot to the quietest place."""
    slot = (1440 - cfg["first_minute"]) // cfg["events_per_day"]
    j = (row.start_minute - cfg["first_minute"]) // slot
    lo, d = cfg["first_minute"] + j * slot, max(spec["minutes"])
    starts = np.arange(lo, lo + slot - cfg["min_gap_minutes"] - d)
    c = np.r_[0, np.cumsum(day.v)]
    return int(starts[np.argmin(c[starts + d] - c[starts])])


def _start_near_level(day, row, spec, cfg):
    """F8 begins where the price is nearest to the high or low of the last hour, inside its own slot."""
    slot = (1440 - cfg["first_minute"]) // cfg["events_per_day"]
    lo = cfg["first_minute"] + (row.start_minute - cfg["first_minute"]) // slot * slot
    starts = np.arange(lo, lo + slot - cfg["min_gap_minutes"] - longest(row.family, spec))
    high, low = day.last_levels(spec["level_minutes"])
    now = day.price_at(starts * MIN)
    far = np.minimum(np.abs(high[starts] / now - 1), np.abs(now / low[starts] - 1))
    return int(starts[np.nanargmin(far)])


def _before_the_hour(day, row, spec, cfg):
    """F9 ends exactly at a full hour: the one nearest to its planned place, inside its own slot."""
    slot = (1440 - cfg["first_minute"]) // cfg["events_per_day"]
    lo, d = cfg["first_minute"] + (row.start_minute - cfg["first_minute"]) // slot * slot, int(np.random.default_rng([*row.seed, 1]).choice(spec["minutes"]))
    hours = np.arange(0, 1440, 60)
    hours = hours[(hours - d >= lo) & (hours + spec["fade_minutes"] <= lo + slot - cfg["min_gap_minutes"] + 10)]
    return int(hours[np.argmin(np.abs(hours - row.start_minute))]) - d


START = {"F9_marking_close": _before_the_hour, "F5_contextual": _quiet_start, FAKE_BREAKOUT: _start_near_level}         # families that choose their own place


def inject(trades, date, symbol, plan, pump_model=None):
    """All planned events of one day and one version. Returns (trades with events, event table)."""
    cfg, day = config.load("synth"), Day(trades, date, symbol)
    tick = cfg["tick"] if symbol in cfg["lot"] else 1e-8           # altcoins are priced in BTC
    shift = np.zeros(len(day.t))
    new, table = [], []
    families = {**cfg["families"], FAKE_BREAKOUT: config.load("fake_breakout")["family"], **config.load("december")["families"]}
    for row in plan.itertuples():
        spec, rng = families[row.family], np.random.default_rng(row.seed)
        start = START[row.family](day, row, spec, cfg) if row.family in START else row.start_minute
        ev = Event(row, start, pump_model)
        lot = cfg["lot"].get(symbol) or infer_lot(day.qty)
        t, q, buy, path, minutes, *own = FAMILIES[row.family](day, ev, spec, cfg, rng)
        if getattr(row, "strength", 1.0) < 1:
            t, q, buy, path, own = weaken(day, row.strength, minutes, rng, t, q, buy, path, own)
        t = t // day.unit * day.unit
        q = np.maximum(np.rint(q / lot), 1) * lot
        move, affected = np.zeros(len(t)), minutes
        if path:
            x, y = np.array(path, float).T
            affected = int(np.ceil(x[-1])) + cfg["tail_minutes"]
            x, y = np.r_[x, affected], np.r_[y, 0.0]
            curve = lambda us: np.interp(us / MIN - start, x, y, left=0.0, right=0.0)
            shift += curve(day.t)
            move = own[0] if own else curve(t)
        price = day.price_at(t) * np.exp(move) + (0 if own else np.where(buy, 0.5, -0.5) * tick)
        new.append(pd.DataFrame({"t": t, "price": price, "qty": q, "buy": buy}))
        table.append({"event_id": row.event_id, "split": row.split, "symbol": symbol, "date": date, "version": row.version, "family": row.family,
                      "level": row.level, "start_minute": start, "end_minute": start + minutes, "affected_until": min(start + affected, 1440),
                      "added_trades": len(t), "added_volume": float(q.sum()),
                      "volume_multiple": float(q.sum() / minutes / np.exp(day.v_med)), "price_move": float(max((y_ for _, y_ in path), key=abs, default=0.0))})
    real = pd.DataFrame({"t": day.t, "price": np.where(shift != 0, day.price * np.exp(shift), day.price), "qty": day.qty, "buy": day.buy,
                         "quote": np.where(shift != 0, np.nan, day.quote)})      # untouched trades keep every field
    allt = pd.concat([real, *new], ignore_index=True).sort_values("t", kind="stable")
    price = np.round(allt.price.to_numpy() / tick) * tick
    price = np.round(price, 8)
    qty = np.round(allt.qty.to_numpy(), 8)
    quote = allt.quote.to_numpy()
    out = pd.DataFrame({"id": day.first_id + np.arange(len(allt)), "price": price, "qty": qty,
                        "quote_qty": np.where(np.isnan(quote), price * qty, quote), "time": (day.day0 + allt.t.to_numpy()) // day.unit, "is_buyer_maker": ~allt.buy.to_numpy(bool)})
    return out, pd.DataFrame(table)

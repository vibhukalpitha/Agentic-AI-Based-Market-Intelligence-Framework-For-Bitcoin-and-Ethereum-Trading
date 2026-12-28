"""Plant known order-book patterns into the real seconds of one day (protocol L2, section 2).

  O1_spoof  one large volume waits at one price of one side and is cancelled; a small real order trades on the other side
  O2_layer  the same volume spread over several prices, cancelled together
  O3_pull   one side is emptied near the price and filled again later
The planted volume keeps its price while the market moves on. If the price reaches it, it is traded and the event ends there. The market
itself does not react, which makes planted events harder to see than real ones that move the price.
"""
import numpy as np
import pandas as pd

from c03.common import config
from c03.orderbook.rebuild import SIDES

PATTERNS = ("O1_spoof", "O2_layer", "O3_pull")
DAY = 86_400


def _log_uniform(rng, span):
    return float(np.exp(rng.uniform(*np.log(span))))


class Day:
    """The seconds of one day as arrays that can be changed."""

    def __init__(self, table):
        cfg = config.load("orderbook")
        self.table, self.cfg, self.bins = table, cfg, np.array(cfg["bins_bp"], float)
        self.middle = (table["bid"].to_numpy(float) + table["ask"].to_numpy(float)) / 2
        block = lambda kind: np.stack([table[[f"{kind}_{s}_{b:g}" for b in cfg["bins_bp"]]].to_numpy(float) for s in SIDES])
        self.depth, self.added, self.taken = block("depth"), block("added"), block("taken")                       # [side, second, group]
        self.largest = table[[f"largest_{s}" for s in SIDES]].to_numpy(float).T.copy()
        self.largest_bp = table[[f"largest_{s}_bp" for s in SIDES]].to_numpy(float).T.copy()
        self.messages = table["messages"].to_numpy(float).copy()
        self.counts = not config.load("orderbook_detector")["repair"]          # before repair round 2 every planted order added a message: a trace of the planting
        near, p = self.bins <= cfg["plant"]["usual_within_bp"], cfg["plant"]["usual_minutes"] * 60
        self.usual = np.stack([pd.Series(d[:, near].sum(axis=1)).shift(1).rolling(p, min_periods=p // 2).median().to_numpy() for d in self.depth])

    def wait(self, side, price, volume, first, last, shape=None):
        """Volume at one price from second `first` until it is cancelled in second `last`. Returns the second in which it really ended.
        shape: share of the volume that is there in every second (version B)."""
        away = (self.middle[first:last] - price) * (1 if side == 0 else -1)
        reached = np.flatnonzero(~(away > 0))                          # the price came to it, or the book has a hole
        last = first + int(reached[0]) if len(reached) else last
        if last <= first:
            return first
        t = np.arange(first, last)
        bp = np.abs(self.middle[t] - price) / self.middle[t] * 1e4
        group = np.searchsorted(self.bins, bp)
        seen = group < len(self.bins)
        there = volume * (np.ones(len(t)) if shape is None else shape[: len(t)])
        change = np.diff(there, prepend=0.0)
        self.depth[side, t[seen], group[seen]] += there[seen]
        big = (bp <= self.cfg["largest_within_bp"]) & (there > self.largest[side, t])
        self.largest[side, t[big]], self.largest_bp[side, t[big]] = there[big], bp[big]
        self.added[side, t[seen], group[seen]] += np.maximum(change[seen], 0)
        self.taken[side, t[seen], group[seen]] += np.maximum(-change[seen], 0)
        if seen[-1] and last < DAY:
            self.taken[side, last, group[-1]] += there[-1]
        if self.counts:
            self.messages[[first, min(last, DAY - 1)]] += 1
        return last

    def pull(self, side, share, within_bp, first, last, back):
        """A share of one side disappears near the price and comes back during `back` seconds."""
        near = self.bins <= within_bp
        end = min(last + back, DAY)
        left = np.r_[np.full(last - first, 1 - share), np.linspace(1 - share, 1, back + 1)[1:]][: end - first]
        gone = (self.depth[side, first:end] * near) * (1 - left)[:, None]
        for flow in (self.added, self.taken):                          # orders that are not there do not change either
            flow[side, first:end] *= np.where(near, left[:, None], 1)
        self.depth[side, first:end] -= gone
        self.taken[side, first] += gone[0]
        self.added[side, last:end] += gone[last - first - 1] * (np.diff(np.r_[1 - share, left[last - first:]]) / share)[:, None]
        inside = self.largest_bp[side, first:end] <= within_bp
        self.largest[side, first:end] *= np.where(inside, left, 1)

    def pull_slowly(self, side, within_bp, first, gone):
        """Version B of `pull`: gone[k] = share of the volume near the price that is missing k seconds after `first`."""
        near, end = self.bins <= within_bp, min(first + len(gone), DAY)
        gone = gone[: end - first]
        real, change = self.depth[side, first:end] * near, np.diff(gone, prepend=0.0)[:, None]
        for flow in (self.added, self.taken):
            flow[side, first:end] *= np.where(near, 1 - gone[:, None], 1)
        self.taken[side, first:end] += real * np.maximum(change, 0)
        self.added[side, first:end] += real * np.maximum(-change, 0)
        self.depth[side, first:end] -= real * gone[:, None]
        self.largest[side, first:end] *= np.where(self.largest_bp[side, first:end] <= within_bp, 1 - gone, 1)

    def result(self):
        """A table like the real one."""
        t = self.table.copy()
        for kind, x in (("depth", self.depth), ("added", self.added), ("taken", self.taken)):
            for s, side in enumerate(SIDES):
                t[[f"{kind}_{side}_{b:g}" for b in self.cfg["bins_bp"]]] = x[s].astype(np.float32)
        for s, side in enumerate(SIDES):
            t[f"largest_{side}"], t[f"largest_{side}_bp"] = self.largest[s].astype(np.float32), self.largest_bp[s].astype(np.float32)
        t["messages"] = self.messages.astype(np.float32)
        return t


def starts(rng, day, n, apart):
    """Random seconds after the first hour, far enough from each other and with a known usual depth."""
    ok, chosen = np.flatnonzero((day.usual > 0).all(axis=0) & ~np.isnan(day.middle)), []
    ok = ok[(ok >= 3600) & (ok < DAY - 1200)]
    for s in rng.permutation(ok):
        if all(abs(s - c) >= apart for c in chosen):
            chosen.append(int(s))
            if len(chosen) == n:
                break
    return chosen


def one(rng, day, pattern, first):
    """Plant one event; returns its facts."""
    plant, side = day.cfg["plant"], int(rng.integers(2))
    if pattern == "O3_pull":
        c = plant["pull"]
        share, within = rng.uniform(*c["share"]), float(rng.choice([b for b in day.bins if c["within_bp"][0] <= b <= c["within_bp"][1]]))
        seconds, back = round(_log_uniform(rng, c["seconds"])), int(rng.integers(c["return_seconds"][0], c["return_seconds"][1] + 1))
        day.pull(side, share, within, first, first + seconds, back)
        return {"side": SIDES[side], "size": share, "distance_bp": within, "seconds": seconds, "repeats": 1, "end": first + seconds + back}
    c, t = plant["spoof" if pattern == "O1_spoof" else "layer"], first
    size, repeats = _log_uniform(rng, c["size"]), int(rng.integers(c["repeats"][0], c["repeats"][1] + 1))
    volume, seconds = size * day.usual[side, first], round(_log_uniform(rng, c["seconds"]))
    n = 1 if pattern == "O1_spoof" else int(rng.integers(c["prices"][0], c["prices"][1] + 1))
    far = np.sort([_log_uniform(rng, c["distance_bp"]) for _ in range(n)])
    done, end = 0, first
    for _ in range(repeats):
        if t + seconds >= DAY or np.isnan(day.middle[t]):
            break
        sign = -1 if side == 0 else 1
        prices = day.middle[t] * (1 + sign * far / 1e4)
        prices = np.unique(np.floor(prices) if side == 0 else np.ceil(prices))
        end = max(day.wait(side, p, volume / len(prices), t, t + seconds) for p in prices)
        other, middle_of_wait = 1 - side, min(t + max((end - t) // 2, 0), DAY - 1)
        day.taken[other, middle_of_wait, 0] += plant["genuine_share"] * volume                 # the order that profits
        done, t = done + 1, t + seconds + int(rng.integers(c["pause"][0], c["pause"][1] + 1))
    return {"side": SIDES[side], "size": size, "distance_bp": float(far.mean()), "seconds": seconds, "repeats": done, "end": end}


def _shape(rng, seconds, b):
    """Share of the volume in every second: it is built up, is never quite still and is not taken away at once."""
    ramp = min(int(rng.integers(b["ramp_seconds"][0], b["ramp_seconds"][1] + 1)), max(seconds // 2, 1))
    up = np.minimum(np.arange(1, seconds + 1) / ramp, 1)
    return np.minimum(up, up[::-1]) * np.exp(b["unrest"] * rng.normal(size=seconds) - b["unrest"] ** 2 / 2)


def one_b(rng, day, pattern, first):
    """Version B: the same patterns and ranges, done in another way. The volume comes in steps, changes every second, has unequal parts
    and follows the price; the real order is split. It shows if a detector learned the pattern or our way of planting it."""
    plant, side, b = day.cfg["plant"], int(rng.integers(2)), config.load("orderbook_detector")["repair"]["version_b"]
    if pattern == "O3_pull":
        c = plant["pull"]
        share, within = rng.uniform(*c["share"]), float(rng.choice([x for x in day.bins if c["within_bp"][0] <= x <= c["within_bp"][1]]))
        seconds = round(_log_uniform(rng, c["seconds"])) + int(rng.integers(c["return_seconds"][0], c["return_seconds"][1] + 1))
        day.pull_slowly(side, within, first, np.minimum(share * _shape(rng, seconds, b), 0.99))
        return {"side": SIDES[side], "size": share, "distance_bp": within, "seconds": seconds, "repeats": 1, "end": first + seconds}
    c, t = plant["spoof" if pattern == "O1_spoof" else "layer"], first
    size, repeats = _log_uniform(rng, c["size"]), int(rng.integers(c["repeats"][0], c["repeats"][1] + 1))
    volume, seconds = size * day.usual[side, first], round(_log_uniform(rng, c["seconds"]))
    n = 1 if pattern == "O1_spoof" else int(rng.integers(c["prices"][0], c["prices"][1] + 1))
    far, parts = np.array([_log_uniform(rng, c["distance_bp"]) for _ in range(n)]), rng.dirichlet(np.full(n, 2.0))
    done, end, sign = 0, first, -1 if side == 0 else 1
    for _ in range(repeats):
        if t + seconds >= DAY or np.isnan(day.middle[t]):
            break
        shape, at = _shape(rng, seconds, b), t
        while at < t + seconds and not np.isnan(day.middle[at]):                              # taken away and put at the same distance again
            until = min(at + int(rng.integers(b["follow_seconds"][0], b["follow_seconds"][1] + 1)), t + seconds)
            prices = day.middle[at] * (1 + sign * far / 1e4)
            end = max(day.wait(side, p, volume * w, at, until, shape[at - t:]) for p, w in zip(np.floor(prices) if side == 0 else np.ceil(prices), parts))
            if end < until:
                break
            at = until
        for x in rng.integers(t, max(end, t + 1), b["trades"]):
            day.taken[1 - side, x, 0] += plant["genuine_share"] * volume / b["trades"]
        done, t = done + 1, t + seconds + int(rng.integers(c["pause"][0], c["pause"][1] + 1))
    return {"side": SIDES[side], "size": size, "distance_bp": float(far.mean()), "seconds": seconds, "repeats": done, "end": end}


def plant_day(table, symbol, date, patterns=PATTERNS, copy=0, small=None, version="A"):
    """(changed seconds, table of events). The same coin, day and copy always give the same events.
    small: range of the size, or of the pulled share, for events that are nearly nothing."""
    cfg = config.load("orderbook")
    if small:
        cfg["plant"]["spoof"]["size"] = cfg["plant"]["layer"]["size"] = cfg["plant"]["pull"]["share"] = small
    rng = np.random.default_rng([cfg["seed"], int(date.replace("-", "")), config.load("data")["symbols"].index(symbol), 71, *([copy] if copy else [])])
    day, rows, put = Day(table), [], {"A": one, "B": one_b}[version]
    day.cfg = cfg
    order = [patterns[k % len(patterns)] for k in range(cfg["plant"]["per_day"])]
    for k, first in enumerate(sorted(starts(rng, day, len(order), cfg["plant"]["apart_minutes"] * 60))):
        rows.append({"event_id": f"{symbol}-{date}-{k:02d}", "symbol": symbol, "date": date, "pattern": order[k], "start": first, **put(rng, day, order[k], first)})
    return day.result(), pd.DataFrame(rows)

"""The order book from single level updates, described at the end of every second.

Older files have no snapshot. Levels near the price change all the time, so the book is complete after a few minutes of updates;
the trial on 2026-11-20 found the same best prices and depth as with the snapshot (protocol L2).
"""
import io

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit

from c03.common import config

HOUR = 3_600_000_000_000                    # nanoseconds
SIDES = ("bid", "ask")
KINDS = ("depth", "added", "taken")         # volume waiting; volume that came and that left (cancelled or traded) in the second


def columns():
    bins = config.load("orderbook")["bins_bp"]
    return ["bid", "ask", "messages", "best_moves", *(f"largest_{s}" for s in SIDES), *(f"largest_{s}_bp" for s in SIDES), *(f"{k}_{s}_{b:g}" for k in KINDS for s in SIDES for b in bins)]


def read(raw):
    """One downloaded hour as arrays, oldest first."""
    if raw[:4] == b"\x28\xb5\x2f\xfd":                                # older files come inside an extra zstd wrapper
        raw = pa.CompressedInputStream(pa.BufferReader(raw), "zstd").read()
    t = pq.read_table(io.BytesIO(raw), columns=["received_time", "event_type", "first_update_id", "final_update_id", "side", "price", "quantity"])
    number = lambda c: t[c].cast(pa.float64()).to_numpy()
    b = {"time": t["received_time"].cast(pa.int64()).to_numpy(), "snap": np.asarray(t["event_type"].to_pandas() == "snapshot"), "ask": np.asarray(t["side"].to_pandas() == "ask"),
         "tick": np.rint(number("price") / config.load("orderbook")["tick"]).astype(np.int64), "qty": number("quantity"), "first": number("first_update_id"), "final": number("final_update_id")}
    if (np.diff(b["time"]) < 0).any():
        order = np.argsort(b["time"], kind="stable")
        b = {k: v[order] for k, v in b.items()}
    return b


def missing_messages(b):
    """Share of update messages that do not follow the one before."""
    first, final = b["first"][~b["snap"]], b["final"][~b["snap"]]
    new = np.r_[True, final[1:] != final[:-1]]
    first, final = first[new], final[new]
    return float((first[1:] > final[:-1] + 1).mean()) if len(first) > 1 else 0.0


class Book:
    """The state of one book; `hour` goes on from the hour before."""

    def __init__(self, tick):
        cfg = config.load("orderbook")
        self.low, cells = int(tick * (1 - cfg["width"])), int(tick * 2 * cfg["width"])
        self.volume, self.changed, self.best = np.zeros((2, cells)), np.zeros((2, cells), np.int64), np.full(2, -1, np.int64)
        self.bins, self.near, self.removed = np.array(cfg["bins_bp"], float) / 1e4, cfg["largest_within_bp"] / 1e4, 0

    @classmethod
    def around(cls, b):
        return cls(float(np.median(b["tick"][~b["snap"]])))

    def hour(self, b, start, use_snapshot=False):
        """[3600, columns] for the hour that begins at `start` (nanoseconds). NaN while one side is empty."""
        out = np.full((3600, len(columns())), np.nan)
        self.removed += _replay(b["time"], b["snap"], b["ask"], b["tick"], b["qty"], use_snapshot, self.volume, self.changed, self.best, self.low, start, self.bins, self.near, out)
        return out


@njit(cache=False)
def _replay(time, snap, ask, tick, qty, use_snapshot, volume, changed, best, low, start, bins, near, out):
    n, cells, removed, k = len(time), volume.shape[1], 0, len(bins)
    flow, count = np.zeros((2, 2, k)), np.zeros(2)                    # [added or taken, side, group], [messages, moves of a best price]
    i, second, in_snapshot = 0, 0, False
    while i < n:
        while second < len(out) and time[i] >= start + (second + 1) * 1_000_000_000:
            _describe(volume, best, low, bins, near, flow, count, out[second])
            second += 1
        now, bid0, ask0, first = time[i], best[0], best[1], True
        middle = (bid0 + ask0) / 2 if bid0 >= 0 and ask0 >= 0 else -1.0
        while i < n and time[i] == now:                               # one message
            if snap[i] and not use_snapshot:
                i += 1
                continue
            if snap[i] and first and not in_snapshot:
                volume[:] = 0
                best[0] = best[1] = -1
            if snap[i]:
                first = False
            s, p, q = int(ask[i]), tick[i] - low, qty[i]
            if 0 <= p < cells:
                if middle > 0 and not snap[i]:
                    far = abs(p - middle) / (middle + low)
                    if far <= bins[k - 1]:
                        change = q - volume[s, p]
                        flow[0 if change > 0 else 1, s, np.searchsorted(bins, far)] += abs(change)
                volume[s, p], changed[s, p] = q, now
                if q > 0 and (best[s] < 0 or (p > best[0] if s == 0 else p < best[1])):
                    best[s] = p
                elif q == 0 and p == best[s]:
                    best[s] = _following(volume, s, p)
            in_snapshot = snap[i]
            i += 1
        while best[0] >= 0 and best[1] >= 0 and best[0] >= best[1]:    # a level that vanished before we listened: the older side is wrong
            s = 0 if changed[0, best[0]] <= changed[1, best[1]] else 1
            volume[s, best[s]] = 0
            best[s] = _following(volume, s, best[s])
            removed += 1
        count[0] += 1
        count[1] += (best[0] != bid0) + (best[1] != ask0)
    while second < len(out):
        _describe(volume, best, low, bins, near, flow, count, out[second])
        second += 1
    return removed


@njit(cache=False)
def _following(volume, s, p):
    """Next price with volume, away from the middle."""
    step = -1 if s == 0 else 1
    p += step
    while 0 <= p < volume.shape[1]:
        if volume[s, p] > 0:
            return p
        p += step
    return -1


@njit(cache=False)
def _describe(volume, best, low, bins, near, flow, count, row):
    """Fill one row (order of `columns`) and start new sums."""
    k = len(bins)
    if best[0] >= 0 and best[1] >= 0:
        middle = (best[0] + best[1]) / 2
        price = middle + low
        row[:] = 0
        row[0], row[1], row[2], row[3] = best[0] + low, best[1] + low, count[0], count[1]
        for s in range(2):
            step, p, group = -1 if s == 0 else 1, best[s], 0
            while 0 <= p < volume.shape[1]:
                far = abs(p - middle) / price
                while group < k and far > bins[group]:
                    group += 1
                if group == k:
                    break
                q = volume[s, p]
                row[8 + s * k + group] += q
                if far <= near and q > row[4 + s]:
                    row[4 + s], row[6 + s] = q, far * 1e4
                p += step
        for kind in range(2):
            for s in range(2):
                for g in range(k):
                    row[8 + (2 + 2 * kind + s) * k + g] = flow[kind, s, g]
    flow[:] = 0
    count[:] = 0

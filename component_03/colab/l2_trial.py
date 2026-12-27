# C03 order book trial, one day (no GPU needed, nothing is trained, nothing is stored on Drive; the raw files stay on Colab and are deleted).
# 1. Can the book be rebuilt from updates alone? Hours of 2026-11-20 that do have a snapshot give the true book to compare with.
# 2. Does the rebuilt book follow the real price on a whole day without any snapshot, and how long does one coin-day take?
import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from numba import njit

URL = "https://api.cryptohftdata.com/v1/download"
KLINES = "https://data.binance.vision/data/spot/daily/klines/{s}/1s/{s}-1s-{d}.zip"
CHECK, DAY = ("2026-11-20", 13, 14), ("BTCUSDT", "2026-03-10")        # (day, hour to warm up, hour to compare), (coin, whole day)
TICK, WIDTH = 0.01, 0.15                                              # price step of both coins; prices further from the start are left out
# Rules, set before the first run
SAME_PRICE, DEPTH_ERROR, FOLLOWS = 0.99, 0.05, 0.99


def download(symbol, date, hour):
    name = f"binance_spot/{date}/{hour:02d}/{symbol}_orderbook.parquet"
    for wait in (5, 30, 60, None):
        r = requests.get(URL, params={"file": name}, timeout=600)
        if r.status_code == 200:
            return r.content
        if wait is None or r.status_code == 404:
            raise SystemExit(f"STOPPED: {name} -> HTTP {r.status_code} {r.text[:200]}. Copy this to Claude.")
        time.sleep(wait)


def read(raw):
    """One hour as arrays, oldest first."""
    if raw[:4] == b"\x28\xb5\x2f\xfd":                                # older files come inside an extra zstd wrapper
        raw = pa.CompressedInputStream(pa.BufferReader(raw), "zstd").read()
    t = pq.read_table(io.BytesIO(raw), columns=["received_time", "event_type", "first_update_id", "final_update_id", "side", "price", "quantity"])
    num = lambda c: t[c].cast(pa.float64()).to_numpy()
    b = {"time": t["received_time"].cast(pa.int64()).to_numpy(), "snap": np.asarray(t["event_type"].to_pandas() == "snapshot"), "ask": np.asarray(t["side"].to_pandas() == "ask"),
         "tick": np.rint(num("price") / TICK).astype(np.int64), "qty": num("quantity"), "first": num("first_update_id"), "final": num("final_update_id")}
    if (np.diff(b["time"]) < 0).any():
        order = np.argsort(b["time"], kind="stable")
        b = {k: v[order] for k, v in b.items()}
    return b


@njit(cache=False)
def replay(time_, snap, ask, tick, qty, use_snap, book, seen, best, low, start, out, last):
    """Apply all rows to the book and describe it at the end of every second of `out`.

    book[side, price], seen = time of the last change, best = [bid, ask] as places in the book (-1 = empty).
    Columns of out: bid, ask, depth within 5 and 10 basis points for bid and ask, volume added and taken away within 10 basis points.
    """
    n, cells, crossed, flow = len(time_), book.shape[1], 0, np.zeros(4)
    i, sec, was_snap = 0, 0, False
    while i < n:
        while sec < len(out) and time_[i] >= start + (sec + 1) * 1_000_000_000:
            describe(book, best, low, out[sec], flow)
            last[sec] = time_[i - 1] if i else 0
            flow[:] = 0
            sec += 1
        now, first_snap = time_[i], True
        while i < n and time_[i] == now:                              # everything that arrived together
            if snap[i] and not use_snap:
                i += 1
                continue
            if snap[i] and first_snap and not was_snap:
                book[:] = 0
                best[0] = best[1] = -1
            if snap[i]:
                first_snap = False
            s, p, q = int(ask[i]), tick[i] - low, qty[i]
            if 0 <= p < cells:
                middle = (best[0] + best[1]) / 2 if best[0] >= 0 and best[1] >= 0 else -1.0
                if middle > 0 and not snap[i] and abs(p - middle) <= 0.001 * (middle + low):
                    change = q - book[s, p]
                    flow[s if change > 0 else 2 + s] += abs(change)
                book[s, p], seen[s, p] = q, now
                if q > 0 and (best[s] < 0 or (p > best[0] if s == 0 else p < best[1])):
                    best[s] = p
                elif q == 0 and p == best[s]:
                    best[s] = following(book, s, p)
            was_snap = snap[i]
            i += 1
        while best[0] >= 0 and best[1] >= 0 and best[0] >= best[1]:    # a level that vanished before we listened: the older side is wrong
            s = 0 if seen[0, best[0]] <= seen[1, best[1]] else 1
            book[s, best[s]] = 0
            best[s] = following(book, s, best[s])
            crossed += 1
    while sec < len(out):
        describe(book, best, low, out[sec], flow)
        last[sec] = time_[n - 1]
        flow[:] = 0
        sec += 1
    return crossed


@njit(cache=False)
def following(book, s, p):
    """Next price with volume, away from the middle."""
    step = -1 if s == 0 else 1
    p += step
    while 0 <= p < book.shape[1]:
        if book[s, p] > 0:
            return p
        p += step
    return -1


@njit(cache=False)
def describe(book, best, low, row, flow):
    if best[0] < 0 or best[1] < 0:
        return
    row[0], row[1] = best[0] + low, best[1] + low
    middle = (best[0] + best[1]) / 2
    near, far = 0.0005 * (middle + low), 0.001 * (middle + low)
    row[2:6] = 0
    for p in range(max(int(middle - far), 0), best[0] + 1):
        row[4] += book[0, p]
        if p >= middle - near:
            row[2] += book[0, p]
    for p in range(best[1], min(int(middle + far) + 1, book.shape[1])):
        row[5] += book[1, p]
        if p <= middle + near:
            row[3] += book[1, p]
    row[6:10] = flow


class Book:
    def __init__(self, tick):
        self.low, cells = int(tick * (1 - WIDTH)), int(tick * 2 * WIDTH)
        self.book, self.seen, self.best = np.zeros((2, cells)), np.zeros((2, cells), np.int64), np.full(2, -1, np.int64)

    def run(self, b, use_snap=False, rows=slice(None)):
        """Per second of the hour the description of the book."""
        x, start = {k: v[rows] for k, v in b.items()}, int(b["time"][len(b["time"]) // 2] // 3_600_000_000_000 * 3_600_000_000_000)
        out, last = np.full((3600, 10), np.nan), np.zeros(3600, np.int64)
        crossed = replay(x["time"], x["snap"], x["ask"], x["tick"], x["qty"], use_snap, self.book, self.seen, self.best, self.low, start, out, last)
        return out, crossed, last


def missing(b):
    """Share of update messages that do not follow the one before."""
    u = ~b["snap"]
    first, final = b["first"][u], b["final"][u]
    new = np.r_[True, final[1:] != final[:-1]]
    first, final = first[new], final[new]
    return float((first[1:] > final[:-1] + 1).mean()), len(first)


def middle_tick(b):
    return float(np.median(b["tick"][~b["snap"]]))


print("PART 1: the book from updates alone against the true book")
passed = []
for symbol in ("BTCUSDT", "ETHUSDT"):
    date, before, hour = CHECK
    a, b = read(download(symbol, date, before)), read(download(symbol, date, hour))
    true, _, _ = Book(middle_tick(a)).run(b, use_snap=True)
    began = int(np.flatnonzero(b["snap"])[0]) if b["snap"].any() else None
    if began is None:
        raise SystemExit("STOPPED: no snapshot in the hour to compare. Copy this to Claude.")
    first_second = int(b["time"][began] // 1_000_000_000 % 3600) + 1
    print(f"{symbol} {date} {hour}h: true book from second {first_second}, messages missing {100 * missing(b)[0]:.3f}%")
    end = a["time"][-1]
    for minutes in (1, 5, 15, 60):
        book = Book(middle_tick(a))
        book.run(a, rows=slice(int(np.searchsorted(a["time"], end - minutes * 60_000_000_000)), None))
        ours, crossed, _ = book.run(b)
        x, y = ours[first_second:], true[first_second:]
        same = float(np.mean((x[:, 0] == y[:, 0]) & (x[:, 1] == y[:, 1])))
        error = [float(np.nanmedian(np.abs(x[:, c] + x[:, c + 1] - y[:, c] - y[:, c + 1]) / (y[:, c] + y[:, c + 1]))) for c in (2, 4)]
        late = [float(np.nanmedian(np.abs(x[k:k + 300, 4:6].sum(1) - y[k:k + 300, 4:6].sum(1)) / y[k:k + 300, 4:6].sum(1))) for k in (0, 1500, 3200)]
        print(f"  warm-up {minutes:2d} min: best bid and ask equal {100 * same:6.2f}% of seconds, median depth error {100 * error[0]:5.2f}% (0.05% around the price), {100 * error[1]:5.2f}% (0.1%); "
              f"0.1% error after 0 / 25 / 53 min: {' / '.join(f'{100 * v:.2f}%' for v in late)}; stale levels removed {crossed}")
        if minutes == 60:
            passed.append(same >= SAME_PRICE and max(error) <= DEPTH_ERROR)
    del a, b

print("\nPART 2: one whole day without snapshots")
symbol, date = DAY
t0, parts, spent, removed, gaps, mb, book = time.time(), [], {"wait for download": 0.0, "read": 0.0, "book": 0.0}, 0, [], 0.0, None
with ThreadPoolExecutor(2) as pool:
    waiting = [pool.submit(download, symbol, date, h) for h in range(2)]
    for h in range(24):
        t = time.time()
        raw = waiting[h].result()
        waiting[h] = None
        if h + 2 < 24:
            waiting.append(pool.submit(download, symbol, date, h + 2))   # never more than two files in memory
        spent["wait for download"] += time.time() - t
        t = time.time()
        b = read(raw)
        spent["read"] += time.time() - t
        t, mb = time.time(), mb + len(raw) / 1e6
        book = book or Book(middle_tick(b))
        out, crossed, _ = book.run(b)
        spent["book"] += time.time() - t
        removed, _ = removed + crossed, gaps.append(missing(b)[0])
        parts.append(out)
        print(f"  {h:02d}h: {len(b['time'])} rows", flush=True)
seconds, x = time.time() - t0, np.concatenate(parts)
table = pd.DataFrame(x, columns=["bid", "ask", "bid_5", "ask_5", "bid_10", "ask_10", "bid_added", "ask_added", "bid_removed", "ask_removed"]).astype("float32")
size = io.BytesIO()
table.to_parquet(size, compression="zstd")
r = requests.get(KLINES.format(s=symbol, d=date), timeout=300)
if r.status_code == 200:
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        k = pd.read_csv(z.open(z.namelist()[0]), header=None)
    k = k[pd.to_numeric(k[0], errors="coerce").notna()].astype(float)
    second = (k[0].to_numpy() / (1e6 if k[0].iloc[0] > 1e14 else 1e3)).astype(np.int64) % 86400
    traded = k[5].to_numpy() > 0
    close = np.full(86400, np.nan)
    close[second[traded]] = k[4].to_numpy()[traded]
    off = np.abs(close / (x[:, :2].mean(axis=1) * TICK) - 1)[3600:]        # the first hour is the warm-up
    off = off[~np.isnan(off)]
    follows = float(np.mean(off < 0.0002))
    print(f"last trade price within 0.02% of the rebuilt middle price: {100 * follows:.2f}% of {len(off)} seconds; median distance {1e4 * np.median(off):.3f} basis points")
    passed.append(follows >= FOLLOWS)
else:
    print("no price file to compare with: HTTP", r.status_code)
    passed.append(False)
print(f"seconds with a book {100 * np.mean(~np.isnan(x[:, 0])):.2f}%, messages missing {100 * np.mean(gaps):.3f}%, stale levels removed {removed}")
print(f"one coin-day: {mb:.0f} MB downloaded, {seconds:.0f} s in total ({', '.join(f'{k} {v:.0f} s' for k, v in spent.items())}), result {size.tell() / 1e6:.1f} MB")
print(f"180 coin-days would take about {180 * seconds / 3600:.1f} hours")
print("\nRULE:", "BTC rebuild", passed[0], "| ETH rebuild", passed[1], "| follows the price", passed[2], "->", "PASSED" if all(passed) else "FAILED")
print("ALL DONE: copy everything above to Claude.")

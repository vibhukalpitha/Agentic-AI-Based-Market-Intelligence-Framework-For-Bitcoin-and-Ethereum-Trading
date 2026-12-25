"""IntegritySense C03 - Bar Store v2 builder.

Reads Binance Vision spot daily trades (+1m klines for cross-check), computes per-minute and
per-second tables from the RAW trades, writes them as parquet, and deletes the raw zip.

Commands
  day     one day (testing / re-doing a single day)
  run     a date range for one or more symbols; resumable; safe to stop and restart any time
  check   can this machine reach Binance Vision? (first thing to run on Colab)
  recheck compare finished days with the klines again, without the raw trades (small download)
  verify  check the finished store: missing days, id continuity between days, klines cross-check

Examples (PowerShell, from component_03)
  python -m c03 barstore check
  python -m c03 barstore day --symbol BTCUSDT --date 2024-05-01 --allow-download
  python -m c03 barstore run --symbols BTCUSDT ETHUSDT --start 2021-11-01        (Colab only)
  python -m c03 barstore verify --start 2021-11-01 --end 2026-11-30

--store defaults to C03_DATA_DIR/barstore_v2.
Raw downloads are blocked unless C03_RUNTIME=colab or --allow-download is given.

Requires: pandas, numpy, pyarrow, requests
Store layout
  bars_1m/{SYMBOL}/{YYYY}/{SYMBOL}_{date}.parquet   1440 rows per day (one per minute)
  bars_1s/{SYMBOL}/{YYYY}/{SYMBOL}_{date}.parquet   one row per second that had trades
  manifest/days_{SYMBOL}.jsonl                      one line per attempt (status, QC, sizes)
                                                    (an older single days.jsonl is still read)
  logs/                                             run logs
  _c03_raw/                                         temporary downloads (deleted per day; move with --raw-dir)
"""
import argparse
import datetime as dt
import glob
import json
import logging
import os
import shutil
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from c03.common import config
from c03.common import paths as c03_paths
from c03.common.hashing import sha256_file

SCHEMA_VERSION = "bar_store_v2"
BASE = "https://data.binance.vision/data/spot/daily"
TRADE_COLS = ["id", "price", "qty", "quote_qty", "time", "is_buyer_maker"]
KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
              "quote_volume", "n_trades", "taker_buy_base", "taker_buy_quote", "ignore"]

# "Large trade" thresholds in base-asset units. Tier 1 is the primary definition (raw fills, not aggTrades).
# Tiers 2 and 3 are for sensitivity analysis.
LARGE_TIERS = {"BTCUSDT": (0.1, 0.5, 1.0), "ETHUSDT": (2.0, 10.0, 20.0)}
MINUTES = 1440
APPROX_RAW_MB_PER_DAY = 45        # rough zip size of one symbol-day, only used for the printed estimate
APPROX_KLINES_MB_PER_DAY = 0.1
RAW_SUBDIR = "_c03_raw"
VOLUME_TOL = 1e-6                # allowed relative difference from the klines volume
PRICE_TOL = 1e-10                # prices must be the same number, this only absorbs float noise


# --------------------------------------------------------------------------- helpers
def to_ms(series):
    """Binance spot timestamps are ms until 2024 and microseconds from 2025-01-01."""
    s = np.asarray(series, dtype="int64")
    return np.where(s > 10**14, s // 1000, s)


def to_us(series):
    s = np.asarray(series, dtype="int64")
    return np.where(s > 10**14, s, s * 1000)


def group_quantiles(group_idx, values, qs, ngroups):
    """Per-group quantiles (linear interpolation, same as numpy/pandas). Returns [ngroups, len(qs)], NaN for empty groups."""
    out = np.full((ngroups, len(qs)), np.nan)
    if len(values) == 0:
        return out
    order = np.lexsort((values, group_idx))
    v = values[order]
    cnt = np.bincount(group_idx, minlength=ngroups)
    off = np.cumsum(cnt) - cnt
    has = cnt > 0
    n = cnt[has]
    o = off[has]
    for j, q in enumerate(qs):
        pos = (n - 1) * q
        lo = np.floor(pos).astype(np.int64)
        hi = np.ceil(pos).astype(np.int64)
        frac = pos - lo
        out[has, j] = v[o + lo] + (v[o + hi] - v[o + lo]) * frac
    return out


def seg_starts(key):
    """Start positions of runs of equal consecutive values in `key`."""
    return np.flatnonzero(np.r_[True, key[1:] != key[:-1]])


# --------------------------------------------------------------------------- reading
def read_trades(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        member = z.namelist()[0]
        with z.open(member) as f:
            first = f.readline().decode().split(",")[0].strip()
        has_header = not first.lstrip("-").isdigit()
        with z.open(member) as f:
            df = pd.read_csv(f, header=0 if has_header else None, usecols=range(6))
    df.columns = TRADE_COLS
    if df["is_buyer_maker"].dtype != bool:
        df["is_buyer_maker"] = df["is_buyer_maker"].astype(str).str.lower().eq("true")
    return df


def read_klines(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        member = z.namelist()[0]
        with z.open(member) as f:
            first = f.readline().decode().split(",")[0].strip()
        has_header = not first.lstrip("-").isdigit()
        with z.open(member) as f:
            df = pd.read_csv(f, header=0 if has_header else None)
    df.columns = KLINE_COLS[:len(df.columns)]
    df["open_time_ms"] = to_ms(df["open_time"])
    return df


# --------------------------------------------------------------------------- core computation
def compute_bars(df, date, symbol):
    """Raw trades of one UTC day -> (minute_table, second_table, qc_summary)."""
    if symbol not in LARGE_TIERS:
        raise ValueError(f"no large-trade tiers defined for {symbol}")
    tiers = LARGE_TIERS[symbol]
    day0 = int(pd.Timestamp(date, tz="UTC").timestamp() * 1000)

    # Some Binance files contain the same block of rows twice. A trade id is unique, so a row that is
    # identical in every field is the same trade. Rows that share only the id are kept and flagged below.
    n_file = len(df)
    df = df[~df.duplicated()] if df["id"].duplicated().any() else df

    ids = df["id"].to_numpy(np.int64)
    raw_time = df["time"].to_numpy(np.int64)
    price = df["price"].to_numpy(np.float64)
    qty = df["qty"].to_numpy(np.float64)
    quote = df["quote_qty"].to_numpy(np.float64)
    buy = ~df["is_buyer_maker"].to_numpy(bool)          # taker is the buyer
    t_ms = to_ms(raw_time)
    t_us = to_us(raw_time)
    n_all = len(df)
    ts_unit = "microseconds" if n_all and raw_time[0] > 10**14 else "milliseconds"

    # 1) id order
    if n_all > 1 and not (np.diff(ids) >= 0).all():
        o = np.argsort(ids, kind="stable")
        ids, t_ms, t_us, price, qty, quote, buy = ids[o], t_ms[o], t_us[o], price[o], qty[o], quote[o], buy[o]

    # 2) per-minute QC counters (on id order)
    mi_all = (t_ms - day0) // 60_000
    inday = (mi_all >= 0) & (mi_all < MINUTES)
    d = np.diff(ids)
    miss = np.zeros(n_all, np.int64); miss[1:] = np.where(d > 1, d - 1, 0)
    dup = np.zeros(n_all, np.int64); dup[1:] = (d == 0)
    tb = np.zeros(n_all, np.int64); tb[1:] = (np.diff(t_us) < 0)
    mi_in = mi_all[inday].astype(np.int64)
    qc_missing = np.bincount(mi_in, weights=miss[inday], minlength=MINUTES).astype(np.int64)
    qc_dups = np.bincount(mi_in, weights=dup[inday], minlength=MINUTES).astype(np.int64)
    qc_tback = np.bincount(mi_in, weights=tb[inday], minlength=MINUTES).astype(np.int64)
    qc_bad_value = int(((price <= 0) | (qty <= 0) | np.isnan(price) | np.isnan(qty)).sum())

    # 3) keep rows of this day, time order (ties by id)
    ids, t_ms, t_us, price, qty, quote, buy = [a[inday] for a in (ids, t_ms, t_us, price, qty, quote, buy)]
    if len(t_ms) > 1 and not (np.diff(t_ms) >= 0).all():
        o = np.lexsort((ids, t_ms))
        ids, t_ms, t_us, price, qty, quote, buy = ids[o], t_ms[o], t_us[o], price[o], qty[o], quote[o], buy[o]
    n = len(ids)
    if n == 0:
        raise ValueError("no trades inside the day")
    mi = ((t_ms - day0) // 60_000).astype(np.int64)
    si = ((t_ms - day0) // 1000).astype(np.int64)

    # ---- minute segments
    st = seg_starts(mi)
    en = np.r_[st[1:], n]
    mins = mi[st]

    def to_grid(vals, fill=np.nan):
        a = np.full(MINUTES, fill, dtype=np.float64)
        a[mins] = vals
        return a

    bc = lambda w: np.bincount(mi, weights=w, minlength=MINUTES)
    n_trades = np.bincount(mi, minlength=MINUTES)
    volume = bc(qty)
    quote_volume = bc(quote)
    buy_f = buy.astype(np.float64)
    taker_buy_base = bc(qty * buy_f)
    n_buy = bc(buy_f)
    has = n_trades > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        vwap = np.where(volume > 0, quote_volume / volume, np.nan)

    out = {
        "open": to_grid(price[st]),
        "high": to_grid(np.maximum.reduceat(price, st)),
        "low": to_grid(np.minimum.reduceat(price, st)),
        "close": to_grid(price[en - 1]),
        "volume": volume, "quote_volume": quote_volume, "vwap": vwap,
        "taker_buy_base": taker_buy_base,
        "signed_volume": 2 * taker_buy_base - volume,
        "n_trades": n_trades, "n_buy_trades": n_buy.astype(np.int64),
        "n_sell_trades": (n_trades - n_buy).astype(np.int64),
    }

    # quantiles of trade size
    qq = group_quantiles(mi, qty, [0.5, 0.9, 0.99, 1.0], MINUTES)
    out.update(q_p50=qq[:, 0], q_p90=qq[:, 1], q_p99=qq[:, 2], q_max=qq[:, 3])

    # large trades (tier 1 = primary definition) and size buckets
    t1 = tiers[0]
    for j, thr in enumerate(tiers, start=1):
        out[f"lg{j}_n"] = np.bincount(mi[qty >= thr], minlength=MINUTES).astype(np.int64)
    big = qty >= t1
    mid = (qty >= 0.1 * t1) & ~big
    small = qty < 0.1 * t1
    out["lg1_vol"] = bc(qty * big)
    out["lg1_buy_vol"] = bc(qty * (big & buy))
    out["vol_mid"] = bc(qty * mid)
    out["buy_vol_mid"] = bc(qty * (mid & buy))
    out["vol_small"] = bc(qty * small)
    out["buy_vol_small"] = bc(qty * (small & buy))

    # price path inside the minute (trade-level)
    same_m = mi[1:] == mi[:-1]
    r_tr = np.diff(np.log(price))[same_m]
    gi = mi[1:][same_m]
    out["rv_trade"] = np.bincount(gi, weights=r_tr ** 2, minlength=MINUTES)
    out["n_price_changes"] = np.bincount(gi, weights=(r_tr != 0).astype(np.float64), minlength=MINUTES).astype(np.int64)

    # spacing between consecutive trades (microseconds) inside the minute
    gap = np.diff(t_us)[same_m].astype(np.float64)
    gq = group_quantiles(gi, gap, [0.0, 0.5, 1.0], MINUTES)
    out["gap_min_us"], out["gap_med_us"], out["gap_max_us"] = gq[:, 0], gq[:, 1], gq[:, 2]
    gcount = np.bincount(gi, minlength=MINUTES)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["zero_gap_share"] = np.where(gcount > 0, np.bincount(gi, weights=(gap == 0).astype(np.float64), minlength=MINUTES) / gcount, np.nan)

    # buy/sell runs inside the minute
    rs = np.r_[True, (buy[1:] != buy[:-1]) | (mi[1:] != mi[:-1])]
    rst = np.flatnonzero(rs)
    rlen = np.diff(np.r_[rst, n])
    rside = buy[rst]
    rmin = mi[rst]
    n_runs = np.bincount(rmin, minlength=MINUTES)
    out["n_side_switches"] = np.maximum(n_runs - 1, 0).astype(np.int64)
    for name, side in (("max_buy_run", True), ("max_sell_run", False)):
        m = rside == side
        q = group_quantiles(rmin[m], rlen[m].astype(np.float64), [1.0], MINUTES)[:, 0]
        out[name] = np.where(np.isnan(q), 0, q).astype(np.int64)

    # repeated trade sizes (Binance qty has 8 decimals)
    key = np.rint(qty * 1e8).astype(np.int64)
    sz = pd.DataFrame({"m": mi, "k": key}).groupby(["m", "k"], sort=False).size()
    per_m = sz.groupby(level=0)
    nu = per_m.size().reindex(range(MINUTES)).fillna(0).to_numpy().astype(np.int64)
    ms = per_m.max().reindex(range(MINUTES)).fillna(0).to_numpy().astype(np.int64)
    out["n_unique_qty"] = nu
    out["max_same_qty_count"] = ms
    with np.errstate(invalid="ignore", divide="ignore"):
        out["same_qty_share"] = np.where(n_trades > 0, 1.0 - nu / np.maximum(n_trades, 1), np.nan)

    # ---- second table (only seconds with trades)
    sst = seg_starts(si)
    sen = np.r_[sst[1:], n]
    s_sec = si[sst]
    s_n = (sen - sst).astype(np.int64)
    s_min = s_sec // 60
    s_close = price[sen - 1]
    sec = pd.DataFrame({
        "ts_utc": pd.to_datetime(day0 + s_sec * 1000, unit="ms", utc=True).as_unit("ns"),
        "open": price[sst], "high": np.maximum.reduceat(price, sst), "low": np.minimum.reduceat(price, sst),
        "close": s_close,
        "volume": np.add.reduceat(qty, sst),
        "buy_volume": np.add.reduceat(qty * buy_f, sst),
        "n_trades": s_n,
        "n_large": np.add.reduceat((qty >= t1).astype(np.int64), sst),
        "q_max": np.maximum.reduceat(qty, sst),
    })

    # rush / concentration measures from the second table
    out["n_active_sec"] = np.bincount(s_min, minlength=MINUTES).astype(np.int64)
    mst = seg_starts(s_min)
    mx = np.full(MINUTES, 0, np.int64)
    mx[s_min[mst]] = np.maximum.reduceat(s_n, mst)
    out["max_trades_per_sec"] = mx
    sumsq = np.bincount(s_min, weights=(s_n.astype(np.float64)) ** 2, minlength=MINUTES)
    mean = n_trades / 60.0
    out["std_trades_per_sec"] = np.sqrt(np.maximum(sumsq / 60.0 - mean ** 2, 0.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        out["top_sec_share"] = np.where(n_trades > 0, mx / np.maximum(n_trades, 1), np.nan)
    r_s = np.diff(np.log(s_close))
    same_s = s_min[1:] == s_min[:-1]
    gs = s_min[1:][same_s]
    out["rv_1s"] = np.bincount(gs, weights=r_s[same_s] ** 2, minlength=MINUTES)
    mxr = group_quantiles(gs, np.abs(r_s[same_s]), [1.0], MINUTES)[:, 0]
    out["max_abs_ret_1s"] = np.where(np.isnan(mxr), 0.0, mxr)

    # quality flags
    out["qc_missing_ids"], out["qc_dup_ids"], out["qc_time_back"] = qc_missing, qc_dups, qc_tback
    out["qc_flag"] = (qc_missing > 0) | (qc_dups > 0) | (qc_tback > 0)
    out["has_trades"] = has

    minute = pd.DataFrame(out)
    minute.insert(0, "ts_utc", pd.to_datetime(day0 + np.arange(MINUTES) * 60_000, unit="ms", utc=True).as_unit("ns"))

    qc = {
        "rows": int(n_all), "rows_in_day": int(n), "repeated_rows_dropped": int(n_file - n_all),
        "id_first": int(ids[0]), "id_last": int(ids[-1]),
        "id_missing_total": int(qc_missing.sum()), "id_duplicates": int(qc_dups.sum()),
        "time_decreasing": int(qc_tback.sum()), "outside_day": int(n_all - n),
        "bad_values": qc_bad_value,
        "minutes_with_trades": int(has.sum()), "minutes_missing": int((~has).sum()),
        "timestamp_unit": ts_unit,
    }
    return minute, sec, qc


def crosscheck(minute, kl):
    """Compare our minutes with Binance's own 1m klines: trade count, OHLC (exact) and volume."""
    k = kl.set_index("open_time_ms")
    m = minute.copy()
    m["minute_ms"] = ((m["ts_utc"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1)).astype("int64")
    m = m.set_index("minute_ms")
    fields = ["open", "high", "low", "close"]
    j = m.join(k[fields + ["volume", "n_trades"]].add_suffix("_k"), how="inner")
    lost = int((~j["has_trades"] & (j["n_trades_k"] > 0)).sum())      # klines saw trades, we did not
    j = j[j["has_trades"]]
    vol_rel = ((j["volume"] - j["volume_k"]).abs() / j["volume_k"].replace(0, np.nan)).fillna(0)
    same = pd.DataFrame({f: np.isclose(j[f], j[f + "_k"], rtol=PRICE_TOL, atol=0) for f in fields}, index=j.index)
    same["n_trades"] = j["n_trades"] == j["n_trades_k"]
    same["volume"] = vol_rel <= VOLUME_TOL
    bad = j.loc[~same.all(axis=1), "ts_utc"].dt.strftime("%H:%M").tolist()
    share = lambda x: float(x.mean()) if len(j) else None
    return {
        "minutes_compared": int(len(j)),
        "minutes_lost": lost,
        "n_trades_equal_share": share(same["n_trades"]),
        "close_equal_share": share(same["close"]),
        "ohlc_equal_share": share(same[fields].all(axis=1)),
        "volume_max_rel_diff": float(vol_rel.max()) if len(j) else None,
        "mismatch_minutes": len(bad),
        "mismatch_list": bad[:20],
    }


# --------------------------------------------------------------------------- store I/O
def paths(store, symbol, date):
    y = date[:4]
    name = f"{symbol}_{date}.parquet"
    return (os.path.join(store, "bars_1m", symbol, y, name), os.path.join(store, "bars_1s", symbol, y, name))


def write_parquet_atomic(df, path, meta):
    import pyarrow as pa, pyarrow.parquet as pq
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tbl = pa.Table.from_pandas(df, preserve_index=False)
    tbl = tbl.replace_schema_metadata({**(tbl.schema.metadata or {}), **{k.encode(): str(v).encode() for k, v in meta.items()}})
    tmp = path + ".tmp"
    pq.write_table(tbl, tmp, compression="zstd")
    os.replace(tmp, path)


def log_manifest(store, rec):
    os.makedirs(os.path.join(store, "manifest"), exist_ok=True)
    # one file per symbol, so BTC and ETH can be built by two machines on the same Drive
    with open(os.path.join(store, "manifest", f"days_{rec['symbol']}.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def read_manifest(store):
    """Latest record per (symbol, date). The old single days.jsonl is read first, so newer files win."""
    folder = os.path.join(store, "manifest")
    files = [os.path.join(folder, "days.jsonl")] + sorted(glob.glob(os.path.join(folder, "days_*.jsonl")))
    last = {}
    for p in files:
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    last[(r["symbol"], r["date"])] = r
    return last


def process_day(store, symbol, date, trades_zip, klines_zip=None, checks=None):
    t0 = time.time()
    df = read_trades(trades_zip)
    minute, sec, qc = compute_bars(df, date, symbol)
    rec = {"symbol": symbol, "date": date, "status": "ok", "schema": SCHEMA_VERSION, "qc": qc, "checksums": checks or {}}
    if klines_zip:
        rec["crosscheck"] = crosscheck(minute, read_klines(klines_zip))
    meta = {"schema": SCHEMA_VERSION, "symbol": symbol, "date": date, "source": "data.binance.vision spot trades",
            "large_tiers": ",".join(map(str, LARGE_TIERS[symbol]))}
    p1m, p1s = paths(store, symbol, date)
    write_parquet_atomic(sec, p1s, meta)
    write_parquet_atomic(minute, p1m, meta)          # minute file last = "day is complete" marker
    rec["sizes_bytes"] = {"trades_zip": os.path.getsize(trades_zip), "bars_1m": os.path.getsize(p1m), "bars_1s": os.path.getsize(p1s)}
    rec["processing_seconds"] = round(time.time() - t0, 1)
    rec["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    return rec


# --------------------------------------------------------------------------- downloading
def http_download(url, dest, retries=4):
    import requests
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=60) as r:
                if r.status_code == 404:
                    return 404
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code}")
                tmp = dest + ".part"
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                os.replace(tmp, dest)
            return 200
        except Exception as e:
            logging.warning("download attempt %d failed for %s: %s", attempt, url, e)
            if attempt == retries:
                raise
            time.sleep(4 * attempt)


def raw_folder(a):
    """Temporary download folder. Always our own subfolder, because it is deleted at the end of a run."""
    return os.path.join(a.raw_dir or a.store, RAW_SUBDIR)


def fetch_day(raw, symbol, date):
    """Download trades + klines for one day with checksum verification (re-download once on mismatch)."""
    import requests
    os.makedirs(raw, exist_ok=True)
    res = {"symbol": symbol, "date": date, "checks": {}}
    try:
        for kind, tag in (("trades", "trades"), ("klines", "1m")):
            stem = f"{symbol}-{tag}-{date}"
            url = f"{BASE}/{kind}/{symbol}" + ("/1m" if kind == "klines" else "") + f"/{stem}.zip"
            dest = os.path.join(raw, stem + ".zip")
            for attempt in (1, 2):
                code = http_download(url, dest)
                if code == 404:
                    if kind == "trades":
                        res["status"] = "missing_source"
                        return res
                    res["checks"][kind] = {"ok": None, "note": "klines 404"}
                    dest = None
                    break
                cs = requests.get(url + ".CHECKSUM", timeout=30)
                if cs.status_code != 200:
                    res["checks"][kind] = {"ok": None, "note": "no checksum file"}
                    break
                expected = cs.text.split()[0].strip().lower()
                actual = sha256_file(dest)
                res["checks"][kind] = {"expected": expected, "actual": actual, "ok": expected == actual}
                if expected == actual:
                    break
                logging.warning("checksum mismatch %s (attempt %d)", stem, attempt)
            else:
                res["status"] = "checksum_fail"
                return res
            res["trades_zip" if kind == "trades" else "klines_zip"] = dest
        res["status"] = "downloaded"
    except Exception as e:  # network trouble: leave for the next run
        res["status"] = "download_error"
        res["error"] = repr(e)
    return res


def cleanup_raw(res):
    for k in ("trades_zip", "klines_zip"):
        p = res.get(k)
        if p and os.path.exists(p):
            os.remove(p)


# --------------------------------------------------------------------------- commands
def daterange(start, end):
    d = start
    while d <= end:
        yield d.isoformat()
        d += dt.timedelta(days=1)


def setup_logging(store, name):
    os.makedirs(os.path.join(store, "logs"), exist_ok=True)
    fn = os.path.join(store, "logs", f"{name}_{dt.datetime.now():%Y%m%d_%H%M%S}.log")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(fn, encoding="utf-8"), logging.StreamHandler(sys.stdout)])


def cmd_day(a):
    setup_logging(a.store, "day")
    if a.local_trades:
        rec = process_day(a.store, a.symbol, a.date, a.local_trades, a.local_klines)
    else:
        res = fetch_day(raw_folder(a), a.symbol, a.date)
        if res["status"] != "downloaded":
            logging.error("fetch failed: %s", res)
            return 1
        rec = process_day(a.store, a.symbol, a.date, res["trades_zip"], res.get("klines_zip"), res["checks"])
        if not a.keep_raw:
            cleanup_raw(res)
    log_manifest(a.store, rec)
    print(json.dumps(rec, indent=2))
    return 0


def cmd_run(a):
    setup_logging(a.store, "run")
    start = dt.date.fromisoformat(a.start)
    end = dt.date.fromisoformat(a.end) if a.end else dt.datetime.now(dt.timezone.utc).date() - dt.timedelta(days=1)
    raw = raw_folder(a)
    os.makedirs(raw, exist_ok=True)
    manifest = read_manifest(a.store)
    todo = []
    for sym in a.symbols:
        for d in daterange(start, end):
            p1m, _ = paths(a.store, sym, d)
            if os.path.exists(p1m):
                continue
            if manifest.get((sym, d), {}).get("status") == "missing_source" and not a.recheck_missing:
                continue
            todo.append((sym, d))
    logging.info("days to do: %d (symbols %s, %s .. %s)", len(todo), a.symbols, start, end)
    stats = {"ok": 0, "missing_source": 0, "failed": 0}
    t_run = time.time()
    pool = ThreadPoolExecutor(max_workers=a.download_workers)
    futs = {}

    def submit(i):
        if i < len(todo) and i not in futs:
            futs[i] = pool.submit(fetch_day, raw, *todo[i])

    try:
        for i in range(min(a.prefetch, len(todo))):
            submit(i)
        for i, (sym, d) in enumerate(todo):
            submit(i + a.prefetch)
            res = futs.pop(i).result()
            free_gb = min(shutil.disk_usage(p).free for p in (a.store, raw)) / 1e9
            if free_gb < a.min_free_gb:
                logging.error("only %.1f GB free - stopping (re-run later)", free_gb)
                stats["stopped"] = 1
                cleanup_raw(res)
                break
            if res["status"] == "downloaded":
                try:
                    try:
                        rec = process_day(a.store, sym, d, res["trades_zip"], res.get("klines_zip"), res["checks"])
                    except Exception as first_err:      # e.g. a one-off read error: re-download once and retry
                        logging.warning("processing %s %s failed (%r) - re-downloading once", sym, d, first_err)
                        cleanup_raw(res)
                        res = fetch_day(raw, sym, d)
                        if res["status"] != "downloaded":
                            raise RuntimeError(f"re-download failed: {res['status']}")
                        rec = process_day(a.store, sym, d, res["trades_zip"], res.get("klines_zip"), res["checks"])
                    log_manifest(a.store, rec)
                    stats["ok"] += 1
                    cc = rec.get("crosscheck", {})
                    flag = "" if cc.get("n_trades_equal_share") in (1.0, None) else "  <-- klines mismatch"
                    logging.info("[%d/%d] %s %s ok  rows=%d  %.1fs%s", i + 1, len(todo), sym, d, rec["qc"]["rows"], rec["processing_seconds"], flag)
                except Exception as e:
                    stats["failed"] += 1
                    logging.exception("processing failed %s %s", sym, d)
                    log_manifest(a.store, {"symbol": sym, "date": d, "status": "process_error", "error": repr(e)})
                finally:
                    cleanup_raw(res)
            else:
                st = res["status"]
                stats["missing_source" if st == "missing_source" else "failed"] += 1
                logging.warning("[%d/%d] %s %s %s %s", i + 1, len(todo), sym, d, st, res.get("error", ""))
                log_manifest(a.store, {"symbol": sym, "date": d, "status": st, "error": res.get("error"), "checksums": res.get("checks")})
                cleanup_raw(res)
    except KeyboardInterrupt:
        logging.warning("stopped by user - run the same command again to resume")
        stats["stopped"] = 1
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        shutil.rmtree(raw, ignore_errors=True)
    logging.info("finished: %s in %.1f min", stats, (time.time() - t_run) / 60)
    return 2 if stats["failed"] or stats.get("stopped") else 0


def cmd_check(a):
    """Can this machine reach Binance Vision? (run this first on Colab)"""
    import requests
    url = f"{BASE}/trades/BTCUSDT/BTCUSDT-trades-2024-05-01.zip"
    try:
        r = requests.head(url, timeout=30)
        size = int(r.headers.get("Content-Length", 0))
        print(f"status={r.status_code}  size={size} bytes  (expected 200 and 32735093)")
        ok = r.status_code == 200
    except Exception as e:
        print("cannot reach Binance Vision:", repr(e)); ok = False
    if a.store:
        os.makedirs(a.store, exist_ok=True)
        print(f"free disk at store: {shutil.disk_usage(a.store).free / 1e9:.1f} GB")
    print("CHECK OK" if ok else "CHECK FAILED")
    return 0 if ok else 1


def recheck_day(store, symbol, date, raw, rec):
    """Download only the klines of one finished day and compare them with the stored minutes again."""
    import requests
    stem = f"{symbol}-1m-{date}"
    url, dest = f"{BASE}/klines/{symbol}/1m/{stem}.zip", os.path.join(raw, stem + ".zip")
    try:
        if http_download(url, dest) == 404:
            raise RuntimeError("klines file not found")
        cs = requests.get(url + ".CHECKSUM", timeout=30)
        cs.raise_for_status()
        if cs.text.split()[0].strip().lower() != sha256_file(dest):
            raise RuntimeError("klines checksum mismatch")
        minute = pd.read_parquet(paths(store, symbol, date)[0], columns=["ts_utc", "has_trades", "open", "high", "low", "close", "volume", "n_trades"])
        return {**rec, "crosscheck": crosscheck(minute, read_klines(dest)), "rechecked_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    finally:
        if os.path.exists(dest):
            os.remove(dest)


def recheck_todo(a):
    return [(k, r) for k, r in sorted(read_manifest(a.store).items())
            if r["status"] == "ok" and "ohlc_equal_share" not in (r.get("crosscheck") or {})]


def cmd_recheck(a):
    """Bring days checked by an older version up to the exact klines check. Resumable; raw trades are not needed."""
    setup_logging(a.store, "recheck")
    raw, todo = raw_folder(a), recheck_todo(a)
    os.makedirs(raw, exist_ok=True)
    logging.info("days to compare again: %d", len(todo))
    failed = 0
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(recheck_day, a.store, s, d, raw, rec): (s, d) for (s, d), rec in todo}
        for i, f in enumerate(as_completed(futs), start=1):
            try:
                log_manifest(a.store, f.result())
            except Exception as e:
                failed += 1
                logging.error("%s %s: %r", *futs[f], e)
            if i % 200 == 0 or i == len(todo):
                logging.info("[%d/%d] compared, %d failed", i, len(todo), failed)
    shutil.rmtree(raw, ignore_errors=True)
    return 2 if failed else 0


def day_problems(rec, known=None):
    """(problems, notes) of one finished day. `known` is its entry in data.yaml known_kline_differences."""
    problems, notes = [], []
    if rec["qc"]["bad_values"]:
        problems.append(f"{rec['qc']['bad_values']} trades with invalid price or quantity")
    if rec["qc"].get("repeated_rows_dropped"):
        notes.append(f"{rec['qc']['repeated_rows_dropped']} repeated rows in the Binance file were dropped")
    cc = rec.get("crosscheck")
    if not cc:
        problems.append("never compared with the klines")
    elif "ohlc_equal_share" not in cc:
        problems.append("compared by an older, looser check: run `recheck`")
    else:
        if cc["minutes_lost"]:
            problems.append(f"{cc['minutes_lost']} minutes have klines trades but no raw trades")
        if cc["mismatch_minutes"]:
            text = f"{cc['mismatch_minutes']} minutes differ from the klines: {', '.join(cc['mismatch_list'])}"
            if known and cc["mismatch_list"] == known["minutes"] and cc["mismatch_minutes"] == len(known["minutes"]):
                notes.append(f"{text} (known: {known['reason']})")
            else:
                problems.append(text)
    return problems, notes


def cmd_verify(a):
    """Every requested day must be present, finished and equal to the klines. No data is a problem too."""
    man = read_manifest(a.store)
    known = config.load("data")["bar_store"]["known_kline_differences"]
    problems = 0
    symbols = a.symbols or sorted({s for s, _ in man})
    if not symbols:
        print(f"no manifest found in {a.store}")
        problems += 1
    for sym in symbols:
        days = sorted(d for (s, d) in man if s == sym)
        first, last = a.start or (days[0] if days else None), a.end or (days[-1] if days else None)
        if first is None or last is None:
            print(f"{sym}: no days in the manifest")
            problems += 1
            continue
        expected = list(daterange(dt.date.fromisoformat(first), dt.date.fromisoformat(last)))
        ok = [d for d in expected if man.get((sym, d), {}).get("status") == "ok"]
        bad = [(d, man[(sym, d)]["status"]) for d in expected if (sym, d) in man and man[(sym, d)]["status"] != "ok"]
        absent = [d for d in expected if (sym, d) not in man]
        print(f"{sym}: {first} .. {last}  expected {len(expected)} days, {len(ok)} ok, {len(bad)} not ok, {len(absent)} never built")
        for d, st in bad[:50]:
            print("   not ok:", d, st)
        if absent:
            print("   never built:", absent[:20], "..." if len(absent) > 20 else "")
        problems += len(bad) + len(absent)

        names = {f for y in {d[:4] for d in ok} for f in _listdir(os.path.join(a.store, "bars_1m", sym, y))}
        lost = [d for d in ok if f"{sym}_{d}.parquet" not in names]
        if lost:
            print(f"   file missing for {len(lost)} finished days:", lost[:20])
            problems += len(lost)

        prev = None
        for d in ok:
            r = man[(sym, d)]
            if prev and (dt.date.fromisoformat(d) - dt.date.fromisoformat(prev[0])).days == 1 and r["qc"]["id_first"] != prev[1] + 1:
                print(f"   id jump between {prev[0]} and {d}: {prev[1]} -> {r['qc']['id_first']}")
                problems += 1
            prev = (d, r["qc"]["id_last"])
            found, notes = day_problems(r, known.get(sym, {}).get(d))
            for reason in found:
                print(f"   PROBLEM {d}: {reason}")
            for note in notes:
                print(f"   note {d}: {note}")
            problems += len(found)
            q = r["qc"]
            if q["id_missing_total"] or q["id_duplicates"] or q["time_decreasing"] or q["minutes_missing"]:
                print(f"   note {d}: missing_ids={q['id_missing_total']} dup={q['id_duplicates']} tback={q['time_decreasing']} empty_minutes={q['minutes_missing']}")
    print("verify done, problems:", problems)
    return 0 if problems == 0 else 2


def _listdir(path):
    return os.listdir(path) if os.path.isdir(path) else []


def download_allowed(a):
    """Raw trades are only downloaded on Colab, unless the user says so explicitly."""
    mb = APPROX_RAW_MB_PER_DAY
    if a.cmd == "day":
        if a.local_trades:
            return True
        n_days = 1
    elif a.cmd == "recheck":
        n_days, mb = len(recheck_todo(a)), APPROX_KLINES_MB_PER_DAY
    elif a.cmd == "run":
        end = dt.date.fromisoformat(a.end) if a.end else dt.datetime.now(dt.timezone.utc).date() - dt.timedelta(days=1)
        n_days = max((end - dt.date.fromisoformat(a.start)).days + 1, 0) * len(a.symbols)
    else:
        return True
    print(f"expected download: up to {n_days} symbol-days, about {n_days * mb / 1000:.2f} GB (finished days are skipped)")
    if a.allow_download or os.environ.get("C03_RUNTIME", "").lower() == "colab":
        return True
    print("BLOCKED: raw downloads run on Colab. Add --allow-download only if you really want this on the laptop.")
    return False


def build_parser():
    ap = argparse.ArgumentParser(prog="c03 barstore", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("day", help="build one day")
    d.add_argument("--symbol", default="BTCUSDT"); d.add_argument("--date", required=True)
    d.add_argument("--keep-raw", action="store_true")
    d.add_argument("--local-trades"); d.add_argument("--local-klines")
    r = sub.add_parser("run", help="build a date range (resumable)")
    r.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    r.add_argument("--start", default="2021-11-01"); r.add_argument("--end", help="default: yesterday (UTC)")
    r.add_argument("--prefetch", type=int, default=2)
    r.add_argument("--download-workers", type=int, default=2); r.add_argument("--min-free-gb", type=float, default=5.0)
    r.add_argument("--recheck-missing", action="store_true")
    k = sub.add_parser("recheck", help="compare finished days with the klines again (small download)")
    k.add_argument("--workers", type=int, default=8)
    for p in (d, r, k):
        p.add_argument("--raw-dir", help="local folder for temporary downloads (use /content on Colab, never Drive)")
        p.add_argument("--allow-download", action="store_true")
    c = sub.add_parser("check", help="can this machine reach Binance Vision?")
    v = sub.add_parser("verify", help="check the finished store")
    v.add_argument("--symbols", nargs="+"); v.add_argument("--start"); v.add_argument("--end")
    for p in (d, r, k, c, v):
        p.add_argument("--store", help="default: C03_DATA_DIR/barstore_v2")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.store is None and a.cmd != "check":
        a.store = str(c03_paths.data_dir() / "barstore_v2")
    if not download_allowed(a):
        return 3
    return {"day": cmd_day, "run": cmd_run, "recheck": cmd_recheck, "verify": cmd_verify, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

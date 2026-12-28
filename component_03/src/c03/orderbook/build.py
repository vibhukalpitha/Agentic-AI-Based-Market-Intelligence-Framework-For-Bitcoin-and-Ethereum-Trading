"""Commands: python -m c03 orderbook <plan | days | verify | train | tune | check | diagnose | arms | test | pack>   (protocol L2)

  plan    the chosen days
  days    download the chosen days hour by hour, rebuild the books, keep one row per second, drop the download
  verify  quality of all finished days
  train   train the order-book detectors on TRAIN days; finished models are kept
  tune    compare them on TUNE days, choose one and freeze it
  check   checks before TEST (section 5): rules, placebo, second channel
  diagnose  why the placebo failed before the repair (section 6)
  arms    train larger transformers, compare them on TUNE and keep one (section 8, GPU)
  test    open TEST, once
  pack    zip the results and the chosen models for the laptop

A stopped run goes on where it was. The downloads are large (30 to 50 GB in all), so `days` only runs on Colab.
"""
import argparse
import json
import logging
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

from c03.common import config, paths
from c03.common import logging as c03_logging
from c03.common.hashing import sha256_config
from c03.data.barstore import write_parquet_atomic

log = logging.getLogger("c03.orderbook")
WORKERS = 2


class MissingHour(Exception):
    """The provider has no file for an hour of this day."""


def settings():
    return sha256_config({k: v for k, v in config.load("orderbook").items() if k not in ("status", "requests_per_minute", "quality", "plant")})


def split_of(date):
    return next((n for n, s in config.load("orderbook")["splits"].items() if s["start"] <= date <= s["end"]), None)


def plan():
    """For every part of the period its days in the order in which they are tried."""
    cfg = config.load("orderbook")
    every = pd.date_range(min(s["start"] for s in cfg["splits"].values()), max(s["end"] for s in cfg["splits"].values())).strftime("%Y-%m-%d").to_numpy()
    rng = np.random.default_rng(cfg["seed"])
    return [rng.permutation(p)[:cfg["tries"]].tolist() for p in np.array_split(every, cfg["days"])]


def file_of(symbol, date):
    return paths.data_dir() / "orderbook" / symbol / f"{symbol}_{date}.parquet"


def facts(file):
    """What was stored about a finished day; None if it is missing or built with other settings."""
    if not file.exists():
        return None
    meta = json.loads((pq.read_schema(file).metadata or {}).get(b"c03_orderbook", b"{}"))
    return meta if meta.get("settings") == settings() else None


class Source:
    """Downloads that keep below the limit of the provider."""

    def __init__(self, share):
        cfg = config.load("orderbook")
        self.url, self.wait, self.next = cfg["source"], 60 * share / cfg["requests_per_minute"], 0.0

    def hour(self, symbol, when):
        name = f"binance_spot/{when:%Y-%m-%d}/{when:%H}/{symbol}_orderbook.parquet"
        for pause in (5, 30, 60, 120, None):
            time.sleep(max(self.next - time.time(), 0))
            self.next = time.time() + self.wait
            try:
                r = requests.get(self.url, params={"file": name}, timeout=300)
            except requests.RequestException as e:
                reason = type(e).__name__
            else:
                if r.status_code == 200:
                    return r.content
                if r.status_code == 404:
                    raise MissingHour(name)
                reason = f"HTTP {r.status_code}"
            if pause is None:
                raise RuntimeError(f"{name}: {reason}")
            time.sleep(pause)


def shorter(x):
    """float32 with 12 instead of 24 bits of precision (0.02%): the files become much smaller."""
    x = x.astype(np.float32)
    keep = np.isfinite(x)
    bits = np.where(keep, x, 0).view(np.uint32) + np.uint32(1 << 11) & np.uint32(0xFFFFF000)
    return np.where(keep, bits.view(np.float32), x)


def follows(symbol, date, table):
    """Share of seconds with trades whose last trade is close to the middle price of the book."""
    from c03.data import barstore
    f = barstore.paths(str(paths.data_dir() / "barstore_v2"), symbol, date)[1]
    if not os.path.exists(f):
        return None
    b = pd.read_parquet(f, columns=["ts_utc", "close"])
    second = ((b["ts_utc"] - pd.Timestamp(date, tz="UTC")).dt.total_seconds()).to_numpy().astype(int)
    middle = (table["bid"] + table["ask"]).to_numpy()[second] / 2 * config.load("orderbook")["tick"]
    off = np.abs(b["close"].to_numpy() / middle - 1)
    return round(float(np.mean(off[~np.isnan(off)] < config.load("orderbook")["quality"]["follows_within"])), 4)


def build_day(source, symbol, date):
    """One row per second. The hour before the day only fills the book."""
    from c03.orderbook import rebuild
    day, book, parts, lost, size = pd.Timestamp(date, tz="UTC"), None, [], [], 0
    hours = [day + pd.Timedelta(hours=h) for h in range(-1, 24)]
    with ThreadPoolExecutor(1) as ahead:                              # the next hour is loaded while this one is replayed
        waiting = ahead.submit(source.hour, symbol, hours[0])
        for k, when in enumerate(hours):
            raw = waiting.result()
            if k + 1 < len(hours):
                waiting = ahead.submit(source.hour, symbol, hours[k + 1])
            size += len(raw)
            b = rebuild.read(raw)
            book = book or rebuild.Book.around(b)
            rows = book.hour(b, when.value)
            if k:
                parts.append(rows)
                lost.append(rebuild.missing_messages(b))
    names = rebuild.columns()
    x = np.concatenate(parts)
    table = pd.DataFrame({n: x[:, i] if n in ("bid", "ask") else shorter(x[:, i]) for i, n in enumerate(names)})
    meta = {"settings": settings(), "symbol": symbol, "date": date, "split": split_of(date), "downloaded_mb": round(size / 1e6), "seconds_with_book": round(float(table["bid"].notna().mean()), 5),
            "missing_messages": round(float(np.mean(lost)), 6), "stale_levels": book.removed, "price_follows": follows(symbol, date, table)}
    table.insert(0, "ts_utc", pd.date_range(day, periods=86400, freq="s"))
    write_parquet_atomic(table, str(file_of(symbol, date)), {"c03_orderbook": json.dumps(meta)})
    return meta


def build_part(job):
    """One coin in one part of the period: the first of its days that is complete."""
    symbol, days = job
    source = Source(WORKERS)
    for date in days:
        t = time.time()
        try:
            return {**build_day(source, symbol, date), "seconds": round(time.time() - t)}
        except MissingHour as e:
            log.warning("%s is not there, another day is taken", e)
    return {"symbol": symbol, "date": None, "tried": days}


def cmd_plan(a):
    for days in plan():
        print(split_of(days[0]), days[0], "then", ", ".join(days[1:]))
    return 0


def cmd_days(a):
    if os.environ.get("C03_RUNTIME") != "colab":
        raise paths.SettingError("30 to 50 GB would be downloaded: run this on Colab")
    jobs = [(s, days) for days in plan() for s in config.load("data")["symbols"]]
    todo = [j for j in jobs if not any(facts(file_of(j[0], d)) for d in j[1])]
    log.info("%d of %d coin-days are ready", len(jobs) - len(todo), len(jobs))
    t0 = time.time()
    with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("spawn")) as pool:
        for k, m in enumerate(pool.map(build_part, todo), 1):
            left = (time.time() - t0) / k * (len(todo) - k) / 60
            log.info("%d of %d: %s %s, %s MB, about %.0f minutes left", k, len(todo), m["symbol"], m["date"], m.get("downloaded_mb"), left)
    return cmd_verify(a)


def good(t):
    """Which rows of a table of facts keep the quality limits."""
    q = config.load("orderbook")["quality"]
    return (t.seconds_with_book >= q["scored_seconds"]) & (t.missing_messages <= q["missing_messages"]) & (pd.to_numeric(t["price_follows"]) >= q["price_follows"])


def good_days(split):
    """[(coin, day)] of one split. An error if a day of the plan was never built."""
    rows = []
    for symbol in config.load("data")["symbols"]:
        for days in plan():
            if split_of(days[0]) != split:
                continue
            m = next((m for m in (facts(file_of(symbol, d)) for d in days) if m), None)
            if m is None:
                raise FileNotFoundError(f"no order book for {symbol} around {days[0]}: run `orderbook days` on Colab")
            rows.append(m)
    t = pd.DataFrame(rows)
    return list(t.loc[good(t) & (t["split"] == split), ["symbol", "date"]].itertuples(index=False, name=None))


def cmd_verify(a):
    rows, empty = [], 0
    for days in plan():
        for symbol in config.load("data")["symbols"]:
            m = next((m for m in (facts(file_of(symbol, d)) for d in days) if m), None)
            empty += m is None
            rows += [m] if m else []
    if not rows:
        raise FileNotFoundError("no order book days yet: run `orderbook days` on Colab")
    t = pd.DataFrame(rows)
    t["ok"] = good(t)
    size = sum(file_of(m["symbol"], m["date"]).stat().st_size for m in rows) / 1e9
    print(t.groupby(["split", "symbol"]).agg(days=("date", "size"), good=("ok", "sum"), first=("date", "min"), last=("date", "max"), lowest_price_follows=("price_follows", "min"),
                                             most_missing=("missing_messages", "max"), lowest_book=("seconds_with_book", "min")).to_string())
    if not t.ok.all():
        print("\nDays below the quality limits (they are left out later):")
        print(t[~t.ok].drop(columns=["settings", "ok"]).to_string(index=False))
    print(f"\n{len(t)} coin-days, {int(t.ok.sum())} good, {empty} still missing, {size:.2f} GB on disk")
    return 0 if empty == 0 else 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="c03 orderbook", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "days", "verify", "train", "tune", "check", "diagnose", "arms", "test", "pack"])
    ap.add_argument("--cpu", action="store_true", help="arms: start without a GPU")
    a = ap.parse_args(argv)
    c03_logging.setup()
    if a.cmd in ("train", "tune", "check", "diagnose", "arms", "test", "pack"):
        from c03.orderbook import arms, check, detector, diagnose, result
        return {"train": detector.cmd_train, "tune": result.cmd_tune, "check": check.cmd_check, "diagnose": diagnose.cmd_diagnose, "arms": arms.cmd_arms, "test": result.cmd_test, "pack": result.cmd_pack}[a.cmd](a)
    return {"plan": cmd_plan, "days": cmd_days, "verify": cmd_verify}[a.cmd](a)

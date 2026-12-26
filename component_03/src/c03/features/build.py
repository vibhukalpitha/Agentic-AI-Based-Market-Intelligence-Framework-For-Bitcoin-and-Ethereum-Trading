"""Commands: python -m c03 features <history | injected>.

  history   normalised features of every day, one file per symbol
  injected  normalised features and labels of the injected days (TRAIN and DEV only before S4)
"""
import argparse
import datetime as dt
import logging
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from c03.common import config, paths
from c03.common import logging as c03_logging
from c03.common.hashing import sha256_config
from c03.data import barstore
from c03.features import normalise, trade_features
from c03.synth import plan

SPAWN = get_context("spawn")            # same behaviour on Windows and Linux, no hang when threads are running
log = logging.getLogger("c03.features")
CONTEXT_DAYS = 8          # 7 days of scaling plus a spare day, so an injected day is scaled exactly like the history
OPEN_SPLITS = ("TRAIN", "DEV")


def settings_hash():
    c = config.load("features")
    return sha256_config({k: c[k] for k in ("groups", "acceleration_minutes", "normalisation")})


def split_of(dates):
    """Split name of each date string."""
    out = np.full(len(dates), "", dtype=object)
    for name, s in config.load("splits")["splits"].items():
        out[(dates >= s["start"]) & (dates <= (s["end"] or "9999"))] = name
    return out


def read_days(store, symbol, days):
    with ThreadPoolExecutor(8) as pool:
        frames = list(pool.map(lambda d: pd.read_parquet(barstore.paths(store, symbol, d)[0], columns=trade_features.COLUMNS), days))
    return pd.concat(frames, ignore_index=True)


def scaled(bars):
    z = normalise.normalise(trade_features.compute(bars))
    names = trade_features.feature_names()
    z[names] = z[names].astype("float32")
    return z


def stress_minutes(bars):
    """Minutes in hours whose realised volatility is above the TRAIN quantile."""
    hour = bars["ts_utc"].dt.floor("h")
    rv = bars["rv_1s"].groupby(hour).sum()
    train = split_of(rv.index.strftime("%Y-%m-%d").to_numpy()) == "TRAIN"
    limit = rv[train].quantile(config.load("models")["data"]["stress_quantile"])
    return hour.map(rv > limit).to_numpy(bool)


def build_history(store, out, symbol, last=None):
    file = Path(out) / f"{symbol}.parquet"
    days = sorted(p.stem.split("_")[1] for p in (Path(store) / "bars_1m" / symbol).rglob("*.parquet"))
    days = [d for d in days if last is None or d <= last]
    bars = read_days(store, symbol, days)
    z = scaled(bars)
    z["stress"] = stress_minutes(bars)
    barstore.write_parquet_atomic(z, str(file), {"features": settings_hash(), "first": days[0], "last": days[-1]})
    return symbol, len(days), float(z[trade_features.feature_names()[0]].notna().mean())


def labels(events, minutes=1440):
    """Per minute: row number of the event in `events` (-1 = none), and True where an event tail remains."""
    inside, tail = np.full(minutes, -1), np.zeros(minutes, bool)
    for i, e in enumerate(events.itertuples()):
        tail[e.end_minute:e.affected_until] = True
        inside[e.start_minute:e.end_minute] = i
    return inside, tail


def build_injected_day(store, injected, out, stamp, version, symbol, date):
    d0 = dt.date.fromisoformat(date)
    before = read_days(store, symbol, [(d0 - dt.timedelta(days=k)).isoformat() for k in range(CONTEXT_DAYS, 0, -1)])
    name = f"{symbol}_{date}.parquet"
    day = pd.read_parquet(Path(injected) / version / "bars_1m" / symbol / date[:4] / name, columns=trade_features.COLUMNS)
    events = pd.read_parquet(Path(injected) / version / "events" / name)
    z = scaled(pd.concat([before, day], ignore_index=True)).iloc[-1440:].reset_index(drop=True)
    inside, tail = labels(events)
    z["event_id"] = np.where(inside >= 0, events["event_id"].to_numpy(object)[inside], None)
    z["tail"] = tail & (inside < 0)
    barstore.write_parquet_atomic(z, str(Path(out) / "injected" / version / name), {"features": settings_hash(), "synth_config": stamp})


def is_current(file, **expected):
    import pyarrow.parquet as pq
    if not file.exists():
        return False
    meta = pq.read_schema(file).metadata or {}
    return all(meta.get(k.encode(), b"").decode() == v for k, v in expected.items())


def cmd_history(a, store, out):
    todo = [s for s in config.load("data")["symbols"] if a.rebuild or not is_current(out / f"{s}.parquet", features=settings_hash())]
    with ProcessPoolExecutor(max(len(todo), 1), mp_context=SPAWN) as pool:
        for symbol, n, share in pool.map(build_history, [store] * len(todo), [out] * len(todo), todo):
            log.info("%s: %d days, %.1f%% of minutes usable", symbol, n, 100 * share)
    return 0


def cmd_injected(a, store, out):
    todo = []
    for extension in (False, True):
        injected, stamp = paths.injected_dir(extension), plan.settings_hash(extension)
        for f in sorted(injected.glob("[AB]/events/*.parquet")):
            version, (symbol, date) = f.parent.parent.name, f.stem.split("_")
            if split_of(np.array([date]))[0] not in OPEN_SPLITS:
                continue
            if not is_current(f, synth_config=stamp):
                raise FileNotFoundError(f"{f.name} was built with older synth settings: run the cell that builds the injected days first")
            if not is_current(out / "injected" / version / f.name, features=settings_hash(), synth_config=stamp):
                todo.append((injected, out, stamp, version, symbol, date))
    with ProcessPoolExecutor(2, mp_context=SPAWN) as pool:
        jobs = [pool.submit(build_injected_day, store, *t) for t in todo]
        for i, j in enumerate(jobs, start=1):
            j.result()
            if i % 20 == 0 or i == len(jobs):
                log.info("[%d/%d] injected days", i, len(jobs))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="c03 features", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["history", "injected"])
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args(argv)
    c03_logging.setup()
    return {"history": cmd_history, "injected": cmd_injected}[a.cmd](a, str(paths.data_dir() / "barstore_v2"), paths.data_dir() / "features")

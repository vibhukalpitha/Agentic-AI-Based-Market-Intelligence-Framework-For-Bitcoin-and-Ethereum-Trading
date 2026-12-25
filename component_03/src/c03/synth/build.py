"""Commands of S2: python -m c03 synth <plan | days | pumps | realism | pack>.

  plan     show how many events each split gets
  days     download the chosen days, add events (versions A and B), rebuild their minutes
  pumps    download the real pump events before 2020 with 7 days of history, build their minutes
  realism  protocol S-R1, writes realism_S-R1.json
  pack     one zip for the laptop
"""
import argparse
import datetime as dt
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from c03.common import config, downloads, paths
from c03.common import logging as c03_logging
from c03.common.hashing import sha256_config
from c03.data import barstore, pack
from c03.synth import injectors, plan, pumps, realism

log = logging.getLogger("c03.synth")


def _files(root, version, symbol, date):
    name = f"{symbol}_{date}.parquet"
    return root / version / "bars_1m" / symbol / date[:4] / name, root / version / "events" / name


def _prefetch(items, fetch, workers):
    """fetch(item) in the background, a few items ahead of the consumer."""
    with ThreadPoolExecutor(workers) as pool:
        waiting = []
        for item in items:
            waiting.append((item, pool.submit(fetch, item)))
            if len(waiting) > workers:
                first, f = waiting.pop(0)
                yield first, f.result()
        for first, f in waiting:
            yield first, f.result()


def cmd_plan(a):
    p = plan.build_plan()
    print(p[p.version == "A"].groupby(["split", "family", "level"]).size().unstack().to_string())
    print(f"{p[['symbol', 'date']].drop_duplicates().shape[0]} symbol-days, {len(p)} events in both versions, plan hash {sha256_config(p.to_dict('list'))[:12]}")
    return 0


def cmd_days(a):
    root, events = a.root, plan.build_plan()
    keys = [k for k in events[["symbol", "date"]].drop_duplicates().itertuples(index=False, name=None)
            if not all(f.exists() for v in config.load("synth")["versions"] for f in _files(root, v, *k))]
    keys = keys[:a.limit]
    if not downloads.allowed(f"{len(keys)} symbol-days", len(keys) * barstore.APPROX_RAW_MB_PER_DAY / 1000, a.allow_download):
        return 3
    raw, failed = os.path.join(a.raw_dir or root, barstore.RAW_SUBDIR), 0
    for i, ((symbol, date), res) in enumerate(_prefetch(keys, lambda k: barstore.fetch_day(raw, *k), 2), start=1):
        try:
            if res["status"] != "downloaded":
                raise RuntimeError(res)
            trades = barstore.read_trades(res["trades_zip"])
            for version in config.load("synth")["versions"]:
                chosen = events[(events.symbol == symbol) & (events.date == date) & (events.version == version)]
                mixed, table = injectors.inject(trades, date, symbol, chosen)
                minute, _, _ = barstore.compute_bars(mixed, date, symbol)
                bars_file, event_file = _files(root, version, symbol, date)
                barstore.write_parquet_atomic(minute, str(bars_file), {"schema": barstore.SCHEMA_VERSION, "injected": version, "synth_config": sha256_config(config.load("synth"))})
                barstore.write_parquet_atomic(table, str(event_file), {"injected": version})
            log.info("[%d/%d] %s %s ok", i, len(keys), symbol, date)
        except Exception as e:
            failed += 1
            log.error("[%d/%d] %s %s failed: %r", i, len(keys), symbol, date, e)
        finally:
            barstore.cleanup_raw(res)
    return 2 if failed else 0


def _pump_file(root, e):
    return root / "pumps" / f"{e.period}_{e.pair}_{e.date}_{e.announced_minute:04d}.parquet"


def _fetch_pump(raw, e):
    """{date: trades} for 8 days, or None when Binance has no file for one of them."""
    days = {}
    for k in range(realism.BURN_IN_DAYS, -1, -1):
        d = (dt.date.fromisoformat(e.date) - dt.timedelta(days=k)).isoformat()
        stem = f"{e.pair}-trades-{d}"
        dest = os.path.join(raw, f"{e.Index}_{stem}.zip")
        try:
            if barstore.http_download(f"{barstore.BASE}/trades/{e.pair}/{stem}.zip", dest) == 404:
                return None
            days[d] = barstore.read_trades(dest)
        finally:
            if os.path.exists(dest):
                os.remove(dest)
    return days


def cmd_pumps(a):
    events = pumps.load_events()
    todo = [e for e in events.itertuples() if not _pump_file(a.root, e).exists()][:a.limit]
    if not downloads.allowed(f"{len(todo)} pump events", len(todo) * 1.4 / 1000, a.allow_download):
        return 3
    raw, skipped = os.path.join(a.raw_dir or a.root, barstore.RAW_SUBDIR), []
    os.makedirs(raw, exist_ok=True)
    for i, (e, days) in enumerate(_prefetch(todo, lambda e: _fetch_pump(raw, e), 8), start=1):
        if days is None:
            skipped.append(f"{e.pair} {e.date}")
            continue
        barstore.write_parquet_atomic(pumps.event_bars(days, e.pair), str(_pump_file(a.root, e)), {"announced_minute": e.announced_minute})
        if i % 20 == 0 or i == len(todo):
            log.info("[%d/%d] pump events", i, len(todo))
    print(f"pump events built: {len(todo) - len(skipped)}, no complete Binance history: {len(skipped)} {skipped}")
    return 0


def _real_fingerprints(root, period):
    out = []
    for f in sorted((root / "pumps").glob(f"{period}_*.parquet")):
        bars = pd.read_parquet(f)
        before, day = bars.iloc[:-1440], bars.iloc[-1440:].reset_index(drop=True)
        out.append(realism.fingerprint(realism.normalised_day(before, day, 0.1), pumps.start_minute(day, int(f.stem.rsplit("_", 1)[1]))))
    return [x for x in out if x is not None]


def cmd_realism(a):
    root, store = a.root, str(paths.data_dir() / "barstore_v2")
    versions, rng = config.load("synth")["versions"], np.random.default_rng(0)
    synthetic, normal = {v: [] for v in versions}, {v: [] for v in versions}
    changed = checked = 0
    for version in versions:
        for event_file in sorted((root / version / "events").glob("*.parquet")):
            events = pd.read_parquet(event_file)
            symbol, date = events.symbol[0], events.date[0]
            day = pd.read_parquet(_files(root, version, symbol, date)[0])
            c, n = realism.changed_minutes(pd.read_parquet(barstore.paths(store, symbol, date)[0]), day, events)
            changed, checked = changed + c, checked + n
            pick = events[(events.split == "TRAIN") & (events.family == "F1_pump_dump") & events.level.isin(["medium", "strong"])]
            if pick.empty:
                continue
            z = realism.normalised_day(realism.read_before(store, symbol, date), day)
            free = np.ones(1440, bool)
            for e in events.itertuples():
                free[max(e.start_minute - realism.WINDOW, 0):e.affected_until] = False
            for e in pick.itertuples():
                synthetic[version].append(realism.fingerprint(z, e.start_minute))
                normal[version].append(realism.fingerprint(z, int(rng.choice(np.flatnonzero(free)[:-realism.WINDOW]))))
    clean = lambda d: {v: [x for x in xs if x is not None] for v, xs in d.items()}
    result = realism.report(_real_fingerprints(root, "calibration"), _real_fingerprints(root, "realism"), clean(synthetic), clean(normal), changed, checked)
    result["synth_config"] = sha256_config(config.load("synth"))
    (root / "realism_S-R1.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


def cmd_pack(a):
    n, size = pack.pack_injected(a.root, paths.data_dir() / "injected.zip")
    print(f"packed {n} files, {size / 1e9:.2f} GB")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="c03 synth", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "days", "pumps", "realism", "pack"])
    ap.add_argument("--raw-dir", help="local folder for temporary downloads (use /content on Colab)")
    ap.add_argument("--allow-download", action="store_true")
    ap.add_argument("--limit", type=int, help="only the first N items, for a quick trial")
    a = ap.parse_args(argv)
    c03_logging.setup()
    a.root = None if a.cmd == "plan" else Path(paths.data_dir()) / "barstore_v2_injected"
    return {"plan": cmd_plan, "days": cmd_days, "pumps": cmd_pumps, "realism": cmd_realism, "pack": cmd_pack}[a.cmd](a)

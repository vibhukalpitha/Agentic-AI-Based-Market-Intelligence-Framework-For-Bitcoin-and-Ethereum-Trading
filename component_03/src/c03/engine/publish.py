"""Fill the database from the scored history: python -m c03 publish. Minutes, episodes, impact of every episode and the library of similar moments."""
import argparse
import logging

import numpy as np
import pandas as pd

from c03.common import config, paths
from c03.common import logging as c03_logging
from c03.engine import registry, state
from c03.engine.evidence import past_scores
from c03.features.trade_features import feature_names
from c03.impact import measure
from c03.impact import run as impact
from c03.models.base import read_json
from c03.scoring import integrity
from c03.similar import index as similar
from c03.store.repository import Repository

log = logging.getLogger("c03.engine")
STRETCH = 96


def library_file(symbol):
    return paths.data_dir() / "similar" / f"{symbol}.npz"


def baseline_minutes():
    f = impact.folder() / "frozen.json"
    return read_json(impact.folder(), "frozen.json")["baseline_minutes"] if f.exists() else max(config.load("impact")["baseline"]["length_minutes_candidates"])


def scored_minutes(symbol):
    parts = [pd.read_parquet(f) for f in sorted((paths.data_dir() / "scores").glob(f"{symbol}_*.parquet"))]
    return pd.concat(parts, ignore_index=True).drop_duplicates("ts_utc").sort_values("ts_utc", ignore_index=True)


def publish_symbol(repo, scorer, symbol):
    t, level = scored_minutes(symbol), past_scores(symbol)["alert"].to_numpy()
    are_ranks = "adopted" in integrity.active()                                      # a refreshed score is stored as ranks already
    ranks = {n: t[n].to_numpy(float) if are_ranks else scorer.rank[n](t[n]) for n in scorer.fusion.inputs}
    minute = pd.DatetimeIndex(t["ts_utc"]).as_unit("s").asi8 // 60
    version = scorer.about["version"]
    first, last = str(t["ts_utc"].iloc[0])[:10], str(t["ts_utc"].iloc[-1])[:10]
    rows = state.minute_rows(symbol, minute, t["p"].to_numpy(), level, scorer.levels, ranks, clean_minutes(symbol, t["ts_utc"], first, last), version)
    episodes = state.episode_rows(symbol, rows, version)
    add_impact(symbol, episodes, first, last)
    repo.replace_period(symbol, int(minute[0]), int(minute[-1]) + 1, rows, episodes)
    return len(rows), len(episodes)


def clean_minutes(symbol, times, first, last):
    root = paths.data_dir() / "barstore_v2" / "bars_1m" / symbol
    files = [f for d in pd.date_range(first, last).strftime("%Y-%m-%d") if (f := root / d[:4] / f"{symbol}_{d}.parquet").exists()]
    b = pd.concat([pd.read_parquet(f, columns=["ts_utc", "has_trades", "qc_flag"]) for f in files])
    ok = pd.Series((b["has_trades"].astype(bool) & ~b["qc_flag"].astype(bool)).to_numpy(), index=pd.DatetimeIndex(b["ts_utc"]))
    return ok[~ok.index.duplicated()].reindex(pd.DatetimeIndex(times), fill_value=False).to_numpy()


def add_impact(symbol, episodes, first, last):
    if not episodes:
        return
    s = impact.series(symbol, first, last)
    zero, length = int(s.times[0].timestamp() // 60), baseline_minutes()
    at = [(e["start_ts"] - zero, e["end_ts"] - zero) for e in episodes]
    table = impact.table(s, symbol, *np.array(at).T, length)
    horizon = config.load("impact")["recovery"]["horizon_minutes"]
    for e, r, size in zip(episodes, table.to_dict("records"), measure.impact_levels(impact.size(table))):
        known = r["recovered"] or e["end_ts"] - zero + horizon < len(s.alert)
        e["recovered"], e["recovery_minutes"], e["impact_level"] = (int(r["recovered"]) if known else None), (int(r["minutes"]) if r["recovered"] else None), size


def build_library(scorer, symbol):
    """The vector of every 15th minute of the whole feature history."""
    t = pd.read_parquet(paths.data_dir() / "features" / f"{symbol}.parquet", columns=["ts_utc", *feature_names()])
    z, minute = t[feature_names()].to_numpy(np.float32), pd.DatetimeIndex(t["ts_utc"]).as_unit("s").asi8 // 60
    bad = np.r_[0, np.cumsum(np.isnan(z).any(axis=1))]
    ends = np.arange(STRETCH - 1, len(z))
    ends = ends[(minute[ends] % config.load("evidence")["similar"]["every_minutes"] == 0) & (bad[ends + 1] == bad[ends - STRETCH + 1]) & (minute[ends] - minute[ends - STRETCH + 1] == STRETCH - 1)]
    parts = [similar.vector(scorer, z[ends[k:k + 4096, None] + np.arange(1 - STRETCH, 1)]).astype(np.float16) for k in range(0, len(ends), 4096)]
    f = library_file(symbol)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, vectors=np.concatenate(parts), minute=minute[ends], version=scorer.about["version"])
    return len(ends)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="c03 publish")
    ap.add_argument("--no-library", action="store_true", help="leave the library of similar moments as it is")
    a = ap.parse_args(argv)
    c03_logging.setup()
    repo, scorer = Repository(), registry.current()
    for symbol in config.load("data")["symbols"]:
        minutes, episodes = publish_symbol(repo, scorer, symbol)
        log.info("%s: %d minutes and %d alerts in %s", symbol, minutes, episodes, repo.file.name)
        if not a.no_library:
            log.info("%s: library of %d earlier stretches", symbol, build_library(scorer, symbol))
    repo.close()
    return 0

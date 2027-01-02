"""Monthly retraining with checks, and the switch between model versions (protocol M7).

python -m c03 retrain --month 2027-01-01
python -m c03 versions list | activate <version> | rollback
"""
import argparse
import logging
import shutil
import time

import numpy as np
import pandas as pd

from c03.common import config, paths
from c03.common import logging as c03_logging
from c03.engine import bundle, registry
from c03.engine.evidence import STRETCH, Planted
from c03.engine.scorer import Scorer
from c03.features.trade_features import feature_names
from c03.models.base import read_json, write_json
from c03.scoring import integrity
from c03.scoring.fusion import Fusion, TailRank

log = logging.getLogger("c03.engine")


def left_out():
    """Alerts that must not count as normal minutes: confirmed manipulation and unclear ones."""
    if not (paths.data_dir() / "c03.sqlite").exists():
        return []
    from c03.store.repository import Repository
    repo = Repository()
    rows = [r for r in repo.confirmations() if r["answer"] != "normal"]
    repo.close()
    at = lambda m: pd.Timestamp(m * 60, unit="s", tz="UTC")
    return [(r["symbol"], at(r["start_ts"]), at(r["end_ts"] or r["start_ts"])) for r in rows]


def check_data(month):
    need = pd.Timestamp(month, tz="UTC") - pd.Timedelta(days=1)
    for symbol in config.load("data")["symbols"]:
        t = pd.read_parquet(paths.data_dir() / "features" / f"{symbol}.parquet", columns=["ts_utc"], filters=[("ts_utc", ">=", need), ("ts_utc", "<", need + pd.Timedelta(days=1))])
        if len(t) < 1440:
            raise ValueError(f"the features of {symbol} do not reach {need:%Y-%m-%d}: add the days to the Bar Store and run `python -m c03 features history --rebuild`")


def fit(live, month):
    """Train every detector of the live version for a new month. Returns (work folder, {detector: folders}, tail ranks, fusion)."""
    from c03.models import refresh, scan, train
    data = train.load_data()
    result = read_json(train.round_folder(), "result_M1.json")
    run, recent, known = train.Run(data, train.round_folder(), result["arm"]), refresh.Recent(month, left_out()), {}
    work = bundle.root() / f"{month}.work"
    if work.exists():
        shutil.rmtree(work)
    places, models, window = {}, {}, result["window_minutes"]
    for name, seeds in live.about["detectors"].items():
        places[name], models[name] = [], []
        for k, s in enumerate(seeds):
            t0, rng, f = time.time(), np.random.default_rng([k, int(month.replace("-", "")), 41]), work / f"{name}_s{k}"
            if name == "scan":
                m = scan.fit(data, month, recent)
            elif name in refresh.GO_ON:
                m = refresh.go_on(data, recent, name, k, month, None, live.folder / "detectors" / s["folder"], rng, known)
            elif name == "comovement":
                m = refresh.fit_comovement(data, recent, rng)
            else:
                m = refresh.fit_windows(run, recent, name, k, window, None, rng)
            m.save(f)
            places[name].append(f)
            models[name].append(m)
            log.info("trained %s for %s in %.0f s", f.name, month, time.time() - t0)
    return work, places, *ranks_of(live, models, data, recent, month)


def ranks_of(live, models, data, recent, month):
    """(tail ranks, fusion) from recent normal minutes and as many of TRAIN, as in protocol M4."""
    new = recent.ends(STRETCH)
    normal = data.usable_stretches(data.clean_minutes(split="TRAIN"), STRETCH)
    old = np.sort(np.random.default_rng([int(month.replace("-", "")), 43]).choice(normal, min(len(new), len(normal)), replace=False))
    inputs, scores = live.fusion.inputs, {n: [] for n in live.fusion.inputs}
    for rows, take in ((new, recent.windows), (old, lambda e, m: data.x[data.rows_of(e, m)])):
        for k in range(0, len(rows), 8192):
            x = take(rows[k:k + 8192], STRETCH)
            for name, seeds in models.items():
                w = x[:, -live.look_back[name]:]
                s = np.mean([m.both(w) if name == "sequence_transformer" else m.score(w) for m in seeds], axis=0)
                for n, v in zip(bundle.LONG, s.T) if name == "sequence_transformer" else [(name, s)]:
                    if n in scores:
                        scores[n].append(v)
    scores = {n: np.concatenate(v) for n, v in scores.items()}
    rank = {n: TailRank.fit(scores[n]) for n in inputs}
    return {n: r.to_dict() for n, r in rank.items()}, Fusion.fit(live.fusion.channels, {n: rank[n](scores[n]) for n in inputs}).to_dict()


def normal_dev_minutes(n):
    """Windows of real DEV days without planted events."""
    s, rng, parts, symbols = config.load("splits")["splits"]["DEV"], np.random.default_rng(5), [], config.load("data")["symbols"]
    planted = {tuple(f.stem.split("_")) for f in (paths.data_dir() / "features" / "injected" / "A").glob("*.parquet")}
    for symbol in symbols:
        t = pd.read_parquet(paths.data_dir() / "features" / f"{symbol}.parquet", filters=[("ts_utc", ">=", pd.Timestamp(s["start"], tz="UTC")), ("ts_utc", "<", pd.Timestamp(s["end"], tz="UTC") + pd.Timedelta(days=1))])
        z, date = t[feature_names()].to_numpy(np.float32), pd.DatetimeIndex(t["ts_utc"]).strftime("%Y-%m-%d")
        bad, ends = np.r_[0, np.cumsum(np.isnan(z).any(axis=1))], np.arange(STRETCH - 1, len(z))
        ends = ends[(bad[ends + 1] == bad[ends - STRETCH + 1]) & ~date.isin([d for x, d in planted if x == symbol])[ends]]
        ends = rng.choice(ends, min(n // len(symbols), len(ends)), replace=False)
        parts.append(z[ends[:, None] + np.arange(1 - STRETCH, 1)])
    return np.concatenate(parts)


def recall_at_level(scorer, planted, normal):
    """Share of planted events with a minute above the score that the ALERT share of normal minutes exceeds."""
    limit = np.quantile(scorer.fused(normal), 1 - scorer.levels["alert"])
    windows, owner = [], []
    for i, e in enumerate(planted.events.itertuples()):
        for m in range(e.start_minute, e.end_minute):
            w = planted.window(e, m)
            if np.isfinite(w).all():
                windows.append(w)
                owner.append(i)
    s = scorer.fused(np.stack(windows))
    best = pd.Series(s).groupby(owner).max().reindex(range(len(planted.events)), fill_value=-np.inf)
    return float((best > limit).mean())


def last_week(scorer, month):
    """Share of the minutes of the last days with an ALERT, over the level itself."""
    c, hit, known = config.load("release"), 0, 0
    end = pd.Timestamp(month, tz="UTC")
    days = config.load("scoring")["reference_days"] + c["last_days"] + 1
    for symbol in config.load("data")["symbols"]:
        t = pd.read_parquet(paths.data_dir() / "features" / f"{symbol}.parquet", filters=[("ts_utc", ">=", end - pd.Timedelta(days=days)), ("ts_utc", "<", end)])
        p = integrity.p_values(scorer.table(t[feature_names()].to_numpy(np.float32))["fused"])[-c["last_days"] * 1440:]
        hit, known = hit + (p <= scorer.levels["alert"]).sum(), known + np.isfinite(p).sum()
    return float(hit / max(known, 1) / scorer.levels["alert"])


def compare(new, live, month):
    c = config.load("release")
    planted, normal = Planted("DEV", new), normal_dev_minutes(c["normal_minutes"])
    recall = {"new": recall_at_level(new, planted, normal), "live": recall_at_level(live, planted, normal)}
    one, t0 = normal[:1], time.perf_counter()
    for _ in range(10):
        new.fused(one)
    seconds, ratio = (time.perf_counter() - t0) / 10, last_week(new, month)
    checks = {"known_abilities": recall["new"] >= recall["live"] - c["max_recall_loss"], "last_week": ratio <= c["max_alert_ratio"], "speed": seconds <= c["max_seconds"]}
    return {"recall": {k: round(v, 3) for k, v in recall.items()}, "alert_ratio_last_week": round(ratio, 3), "seconds_per_minute": round(seconds, 4), "checks": {k: bool(v) for k, v in checks.items()}, "pass": bool(all(checks.values()))}


def cmd_retrain(month):
    month = f"{pd.Timestamp(month):%Y-%m-%d}"
    if (bundle.root() / month).exists():
        raise ValueError(f"model version {month} exists already")
    check_data(month)
    live = registry.current()
    work, places, rank, fusion = fit(live, month)
    until = f"{pd.Timestamp(month) - pd.Timedelta(days=1):%Y-%m-%d}"
    folder = bundle.write(month, places, rank, fusion, live.levels, until, f"trained on from {live.about['version']}", live.about["window_minutes"])
    shutil.rmtree(work)
    r = compare(Scorer(folder), live, month) | {"compared_with": live.about["version"]}
    write_json(bundle.root(), f"release_{month}.json", r)
    print(f"model version {month} against {r['compared_with']}: recall {r['recall']['new']} (live {r['recall']['live']}), alerts in the last week {r['alert_ratio_last_week']} times the level, {r['seconds_per_minute'] * 1000:.0f} ms per minute")
    for name, ok in r["checks"].items():
        print(f"  {'passed' if ok else 'FAILED'}  {name}")
    if r["pass"]:
        registry.activate(month, "monthly retraining, all checks passed")
        print("released. Run `python -m c03 publish` to renew the library of similar moments, then restart the service.")
        return 0
    print(f"not released: {r['compared_with']} stays live")
    return 1


def cmd_versions(a):
    if a.what == "activate":
        registry.activate(a.version, "chosen by hand")
    if a.what == "rollback":
        registry.rollback()
    live = registry.state()["version"]
    for v in registry.versions():
        print(f"{'*' if v['version'] == live else ' '} {v['version']:<20} trained until {v['trained_until']}  {v['note']}")
    return 0


def main(argv):
    ap = argparse.ArgumentParser(prog="c03")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("retrain").add_argument("--month", required=True, help="first day of the month the new version is for")
    v = sub.add_parser("versions")
    v.add_argument("what", choices=["list", "activate", "rollback"])
    v.add_argument("version", nargs="?", default="")
    a = ap.parse_args(argv)
    c03_logging.setup()
    try:
        return cmd_retrain(a.month) if a.cmd == "retrain" else cmd_versions(a)
    except ValueError as e:
        print(f"error: {e}")
        return 1

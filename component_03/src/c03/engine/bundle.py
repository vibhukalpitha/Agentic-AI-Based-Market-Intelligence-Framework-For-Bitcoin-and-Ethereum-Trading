"""One released model version: everything the live service needs in one folder, `models/versions/<version>/`.

  manifest.json    detectors with their fingerprints, tail ranks, fusion, levels, data the models have seen
  detectors/       the saved detectors that enter the fused score
  background.npz   normal stretches of minutes the explanations compare with
A version is never changed after it was written.
"""
import datetime as dt
import shutil

import numpy as np
import pandas as pd

from c03.common import config, paths
from c03.common.versions import libraries
from c03.features import build as features
from c03.features.trade_features import feature_names
from c03.models.base import read_json, write_json
from c03.scoring import integrity
from c03.scoring.fusion import LONG, detectors_of
from c03.scoring.saved import fingerprint

BACKGROUND_DAYS = 90


def root():
    return paths.models_dir() / "versions"


def draw_background(until, minutes, n, seed=0):
    """Normal stretches from the last 90 days that the models may know. [n, minutes, features]"""
    end, parts, rng = pd.Timestamp(until, tz="UTC") + pd.Timedelta(days=1), [], np.random.default_rng([seed, 53])
    symbols = config.load("data")["symbols"]
    for symbol in symbols:
        t = pd.read_parquet(paths.data_dir() / "features" / f"{symbol}.parquet", filters=[("ts_utc", ">=", end - pd.Timedelta(days=BACKGROUND_DAYS)), ("ts_utc", "<", end)])
        z = t[feature_names()].to_numpy(np.float32)
        bad = np.r_[0, np.cumsum(np.isnan(z).any(axis=1))]
        ends = np.arange(minutes - 1, len(z))
        ends = ends[bad[ends + 1] == bad[ends - minutes + 1]]
        parts.append(z[rng.choice(ends, n // len(symbols), replace=False)[:, None] + np.arange(1 - minutes, 1)])
    return np.concatenate(parts)


def write(version, places, rank, fusion, levels, trained_until, note, window, home=None):
    """places: {detector: [folder per seed]}. home: another folder than the one of the released versions."""
    home = home or root()
    final, part = home / version, home / f"{version}.part"
    if final.exists():
        raise ValueError(f"model version {version} exists already: versions are never changed")
    if part.exists():
        shutil.rmtree(part)
    content = {}
    for name, folders in places.items():
        content[name] = []
        for k, f in enumerate(folders):
            shutil.copytree(f, part / "detectors" / f"{name}_s{k}")
            content[name].append({"folder": f"{name}_s{k}", "fingerprint": fingerprint(part / "detectors" / f"{name}_s{k}")})
    np.savez_compressed(part / "background.npz", x=draw_background(trained_until, config.load("unseen")["sequence_transformer"]["minutes"], config.load("evidence")["explain"]["background"] * 2))
    write_json(part, "manifest.json", {"version": version, "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "trained_until": trained_until, "note": note, "window_minutes": window,
                                       "features": features.settings_hash(), "libraries": libraries(), "detectors": content, "rank": rank, "fusion": fusion,
                                       "levels": {k: levels[k] for k in ("alert", "watch", "adaptive")}})
    part.rename(final)
    return final


def write_refreshed():
    """The adopted score with the models of the month after TEST (protocol T1, section 4)."""
    from c03.models import refresh
    r, month = integrity.active(), config.load("splits")["splits"]["LIVE_T"]["start"]
    channels = r["candidates"][r["chosen"]]["channels"]
    names, saved = detectors_of(channels), read_json(integrity.folder(), "month_ranks.json")[month]
    places = {}
    for name in names:
        if name == "scan":
            from c03.models import scan
            places[name] = [scan.folder(month)]
        else:
            places[name] = [refresh.folder(month, name, k) for k in refresh.seeds(name)]
    until = f"{pd.Timestamp(month) - pd.Timedelta(days=1):%Y-%m-%d}"
    window = read_json(refresh.train.round_folder(), "result_M1.json")["window_minutes"]
    return write(month, places, saved["rank"], saved["fusion"], r["levels"], until, f"{r['chosen']} refreshed every month, protocols M4 and T1", window)


def write_first():
    """The first released version: the refreshed score once its month after TEST is ready, otherwise the score without refresh."""
    ready = (integrity.folder() / "month_ranks.json").exists() and integrity.active().get("adopted")
    return write_refreshed() if ready else write_static()


def write_static():
    """The score of `score dev` as a version."""
    from c03.models import relations, scan, train, unseen
    r, s = read_json(integrity.folder(), "frozen.json"), config.load("splits")["splits"]
    m1, seeds = read_json(train.round_folder(), "result_M1.json"), config.load("models")["seeds"]
    places = {}
    for name in detectors_of(r["fusion"]["channels"]):
        if name in train.MAIN:
            places[name] = [train.model_folder(train.round_folder(), m1["arm"], "main", name, m1["window_minutes"], k) for k in seeds]
        elif name == "scan":
            places[name] = [scan.folder()]
        elif name in relations.CLASSES:
            places[name] = [relations.folder(name, k) for k in relations.seeds(name)]
        else:
            places[name] = [unseen.folder(name, k) for k in config.load("unseen")["seeds"]]
    inputs = [n for c in r["fusion"]["channels"] for n in c]
    return write(f"static-{r['settings'][:8]}", places, {n: r["rank"][n] for n in inputs}, r["fusion"], r["levels"], s["TRAIN"]["end"], f"{r['chosen']} without refresh, protocol S4 round {config.load('scoring')['repair_round']}", m1["window_minutes"])

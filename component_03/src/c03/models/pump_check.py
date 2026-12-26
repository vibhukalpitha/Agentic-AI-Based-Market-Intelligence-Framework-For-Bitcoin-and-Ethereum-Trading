"""Real pumps in protocol M1: those before 2019-07 as training events, those of late 2019 as rehearsal of V2 (section 11).

The pumps from 2020 onward are not touched.
"""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from c03.features import normalise, trade_features
from c03.models import evaluate
from c03.synth import pumps

SPAWN = get_context("spawn")        # a forked copy of a process with torch threads can hang
MIN_VALID_SHARE = 0.1               # same as S-R1: altcoins trade in only part of all minutes
CLEAN_DAYS = (4, 5, 6)              # days of the 8-day file used as clean minutes (scaling needs the days before)
WINDOW = (-5, 15)                   # minutes around the announcement, as in the F1 calibration


def read_event(file):
    """(z-values [minutes, features], announced position) of one real pump file."""
    bars = pd.read_parquet(file)
    z = normalise.normalise(trade_features.compute(bars), MIN_VALID_SHARE)[trade_features.feature_names()]
    return z.to_numpy(np.float32), len(bars) - 1440 + int(Path(file).stem.rsplit("_", 1)[1])


def coin(file):
    return Path(file).stem.split("_")[1]


def read_training_event(file, event_minutes):
    """One earlier real pump as training rows: the clean days, then the event day. Empty minutes are 0, as in scoring.

    Column `real`: 1 = normal minute of the coin, 2 = minute of the pump, 0 = not used.
    """
    z, announced = read_event(file)
    day = len(z) - 1440
    start = day + pumps.start_minute(pd.read_parquet(file, columns=["volume"]).iloc[day:].reset_index(drop=True), announced - day)
    traded, m = ~np.isnan(z).any(axis=1), np.arange(len(z))
    first = CLEAN_DAYS[0] * 1440                       # the first hour only fills the windows
    real = np.select([traded & (m >= start) & (m < start + event_minutes), traded & (m >= first + 60) & (m < day)], [2, 1], 0)
    out = pd.DataFrame(np.nan_to_num(z, nan=0.0), columns=trade_features.feature_names())
    out.insert(0, "ts_utc", pd.read_parquet(file, columns=["ts_utc"])["ts_utc"].to_numpy())
    out["real"], out["event_id"] = real, np.where(real == 2, f"REAL-{Path(file).stem}", None)
    return out.iloc[first:].reset_index(drop=True)


def training_events(files, event_minutes):
    with ProcessPoolExecutor(2, mp_context=SPAWN) as pool:
        return [t.assign(symbol=coin(f)) for f, t in zip(files, pool.map(read_training_event, files, [event_minutes] * len(files)))]


def score_minutes(model, z, minutes):
    """Score of every minute with trades. Earlier minutes without trades count as usual (z = 0)."""
    ends = np.flatnonzero(~np.isnan(z).any(axis=1))
    ends = ends[ends >= minutes - 1]
    out = np.full(len(z), np.nan)
    if len(ends):
        out[ends] = model.score(np.nan_to_num(z, nan=0.0)[ends[:, None] + np.arange(1 - minutes, 1)])
    return out


class PriceOnly:
    """Absolute z of the one-minute return, nothing else."""
    def score(self, x):
        return np.abs(x[:, -1, trade_features.feature_names().index("ret_1m")].astype(np.float64))


def measure(scores, announced, ev):
    """Recall, chance level and threshold of one model. `scores`: one array per event."""
    gap, days = ev["episode_gap_minutes"], [d * 1440 for d in CLEAN_DAYS]
    clean = [np.arange(days[0], days[-1] + 1440) for _ in scores]
    flat, place = np.concatenate([s[c] for s, c in zip(scores, clean)]), np.concatenate([c + i * 100_000 for i, c in enumerate(clean)])
    ok = ~np.isnan(flat)
    limit = evaluate.threshold(flat[ok], place[ok], len(scores) * len(days), ev["primary_budget"], gap)
    hit = lambda s, a: bool((s[a + WINDOW[0]:a + WINDOW[1]] > limit).any())
    found = np.array([hit(s, a) for s, a in zip(scores, announced)], float)
    chance = np.array([np.mean([hit(s, a % 1440 + d) for d in days]) for s, a in zip(scores, announced)])
    return found, chance


def run(files, models, minutes, ev, trained_coins=()):
    """`models`: name -> list of detectors (one per seed). `trained_coins`: coins with a pump in the training data."""
    with ProcessPoolExecutor(2, mp_context=SPAWN) as pool:
        data = list(pool.map(read_event, files))
    coins = [coin(f) for f in files]
    new = np.array([c not in trained_coins for c in coins])
    announced, out, found_by = [a for _, a in data], {}, {}
    for name, seeds in {**models, "price_only": [PriceOnly()]}.items():
        pairs = [measure([score_minutes(m, z, minutes) for z, _ in data], announced, ev) for m in seeds]
        found, chance = (np.mean([p[k] for p in pairs], axis=0) for k in (0, 1))
        found_by[name] = found
        out[name] = {"recall": round(float(found.mean()), 3), "ci95": evaluate.bootstrap_days(found, coins, ev["bootstrap"]),
                     "chance": round(float(chance.mean()), 3), "above_chance_ci95": evaluate.bootstrap_days(found - chance, coins, ev["bootstrap"]),
                     "recall_new_coins": round(float(found[new].mean()), 3) if new.any() else None}
    for name, found in found_by.items():
        out[name]["above_price_only"] = round(float((found - found_by["price_only"]).mean()), 3)
    return {"events": len(files), "coins": len(set(coins)), "events_on_new_coins": int(new.sum()), "coin_days_for_threshold": len(files) * len(CLEAN_DAYS), "detectors": out,
            "H-M6": {n: out[n]["above_chance_ci95"][0] > 0 and out[n]["above_price_only"] > 0 for n in ("xgboost", "transformer") if n in out}}

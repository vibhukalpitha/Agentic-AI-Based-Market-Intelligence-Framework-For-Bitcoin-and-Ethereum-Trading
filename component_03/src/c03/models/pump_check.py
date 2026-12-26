"""Protocol M1, section 11: rehearsal of V2 on real pumps of late 2019. The 2020+ hold-out is not touched."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from c03.features import normalise, trade_features
from c03.models import evaluate

SPAWN = get_context("spawn")        # a forked copy of a process with torch threads can hang
MIN_VALID_SHARE = 0.1               # same as S-R1: altcoins trade in only part of all minutes
CLEAN_DAYS = (4, 5, 6)              # days of the 8-day file used as clean minutes (scaling needs the days before)
WINDOW = (-5, 15)                   # minutes around the announcement, as in the F1 calibration


def read_event(file):
    """(z-values [minutes, features], announced position) of one real pump file."""
    bars = pd.read_parquet(file)
    z = normalise.normalise(trade_features.compute(bars), MIN_VALID_SHARE)[trade_features.feature_names()]
    return z.to_numpy(np.float32), len(bars) - 1440 + int(Path(file).stem.rsplit("_", 1)[1])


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


def run(files, models, minutes, ev):
    """`models`: name -> list of detectors (one per seed)."""
    with ProcessPoolExecutor(2, mp_context=SPAWN) as pool:
        data = list(pool.map(read_event, files))
    coins = [Path(f).stem.split("_")[1] for f in files]
    announced, out, found_by = [a for _, a in data], {}, {}
    for name, seeds in {**models, "price_only": [PriceOnly()]}.items():
        pairs = [measure([score_minutes(m, z, minutes) for z, _ in data], announced, ev) for m in seeds]
        found, chance = (np.mean([p[k] for p in pairs], axis=0) for k in (0, 1))
        found_by[name] = found
        out[name] = {"recall": round(float(found.mean()), 3), "ci95": evaluate.bootstrap_days(found, coins, ev["bootstrap"]),
                     "chance": round(float(chance.mean()), 3), "above_chance_ci95": evaluate.bootstrap_days(found - chance, coins, ev["bootstrap"])}
    for name, found in found_by.items():
        out[name]["above_price_only"] = round(float((found - found_by["price_only"]).mean()), 3)
    return {"events": len(files), "coins": len(set(coins)), "coin_days_for_threshold": len(files) * len(CLEAN_DAYS), "detectors": out,
            "H-M6": {n: out[n]["above_chance_ci95"][0] > 0 and out[n]["above_price_only"] > 0 for n in ("xgboost", "transformer") if n in out}}

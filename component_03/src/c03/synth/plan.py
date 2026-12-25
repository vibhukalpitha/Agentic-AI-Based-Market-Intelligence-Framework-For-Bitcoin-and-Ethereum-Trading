"""Which days get which synthetic events. Everything follows from the seed in configs/synth.yaml."""
import datetime as dt
import itertools

import numpy as np
import pandas as pd

from c03.common import config


def split_days(name, exclude=()):
    """Days of one split, without the 7-day burn-in and the embargo at its start."""
    cfg = config.load("splits")
    s = cfg["splits"][name]
    first = dt.date.fromisoformat(s["start"]) + dt.timedelta(days=cfg["embargo_days"])
    last = dt.date.fromisoformat(s["end"])
    days = [(first + dt.timedelta(days=i)).isoformat() for i in range((last - first).days + 1)]
    return [d for d in days if d not in exclude]


def longest(family, spec):
    return 8 if family == "F1_pump_dump" else max(spec.get("minutes", [1]))      # keeps the frozen event places


def build_plan(exclude=("2023-03-24",)):
    """One row per event and version. A and B share the slot, family and level but not the random draws."""
    cfg = config.load("synth")
    symbols = config.load("data")["symbols"]
    rng = np.random.default_rng(cfg["seed"])
    combos = list(itertools.product(cfg["families"], cfg["levels"]))
    slot = (1440 - cfg["first_minute"]) // cfg["events_per_day"]
    rows = []
    for split, n_days in cfg["days_per_split"].items():
        pool = split_days(split, exclude)
        block = np.array_split(np.arange(len(pool)), n_days)              # spread the days over the whole split
        days = [pool[rng.choice(b)] for b in block]
        need = n_days * cfg["events_per_day"]
        queue = [combos[i] for _ in range(-(-need // len(combos))) for i in rng.permutation(len(combos))][:need]
        for i, day in enumerate(days):
            for j in range(cfg["events_per_day"]):
                family, level = queue.pop()
                room = slot - cfg["min_gap_minutes"] - longest(family, cfg["families"][family])
                start = cfg["first_minute"] + j * slot + int(rng.integers(0, room))
                for v, version in enumerate(cfg["versions"]):
                    rows.append({"event_id": f"{split}-{i:03d}-{j}-{version}", "split": split, "symbol": symbols[i % len(symbols)],
                                 "date": day, "version": version, "family": family, "level": level, "start_minute": start,
                                 "seed": [cfg["seed"], list(cfg["days_per_split"]).index(split), i, j, v]})
    return pd.DataFrame(rows)

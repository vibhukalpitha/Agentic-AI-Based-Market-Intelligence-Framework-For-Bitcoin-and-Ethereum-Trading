"""Which days get which synthetic events. Everything follows from the seed in configs/synth.yaml."""
import datetime as dt
import itertools

import numpy as np
import pandas as pd

from c03.common import config
from c03.common.hashing import sha256_config


FAKE_BREAKOUT = "F8_fake_breakout"


def split_days(name, exclude=()):
    """Days of one split, without the 7-day burn-in and the embargo at its start."""
    cfg = config.load("splits")
    s = cfg["splits"][name]
    first = dt.date.fromisoformat(s["start"]) + dt.timedelta(days=cfg["embargo_days"])
    last = dt.date.fromisoformat(s["end"])
    days = [(first + dt.timedelta(days=i)).isoformat() for i in range((last - first).days + 1)]
    return [d for d in days if d not in exclude]


def longest(family, spec):
    if isinstance(spec.get("minutes"), dict):                                    # an event of several parts
        return sum(max(m) for m in spec["minutes"].values())
    return 8 if family == "F1_pump_dump" else max(spec.get("minutes", [1]))      # keeps the frozen event places


def _split_rows(rng, split, index, pool, n_days, versions, seed, prefix, families=None, coin_days=None):
    """The events of one split: days spread over the pool, families and levels in balanced random order. coin_days: fixed (symbol, date) pairs instead."""
    cfg, symbols = config.load("synth"), config.load("data")["symbols"]
    families = families or cfg["families"]
    combos = list(itertools.product(families, cfg["levels"]))
    slot, rows = (1440 - cfg["first_minute"]) // cfg["events_per_day"], []
    if coin_days is None:
        block = np.array_split(np.arange(len(pool)), n_days)              # spread the days over the whole split
        coin_days = [(symbols[i % len(symbols)], pool[rng.choice(b)]) for i, b in enumerate(block)]
    need = n_days * cfg["events_per_day"]
    queue = [combos[i] for _ in range(-(-need // len(combos))) for i in rng.permutation(len(combos))][:need]
    for i, (symbol, day) in enumerate(coin_days):
        for j in range(cfg["events_per_day"]):
            family, level = queue.pop()
            room = slot - cfg["min_gap_minutes"] - longest(family, families[family])
            start = cfg["first_minute"] + j * slot + int(rng.integers(0, room))
            for v, version in enumerate(versions):
                rows.append({"event_id": f"{prefix}-{i:03d}-{j}-{version}", "split": split, "symbol": symbol,
                             "date": day, "version": version, "family": family, "level": level, "start_minute": start,
                             "seed": [seed, index, i, j, v]})
    return rows


def build_plan(exclude=("2023-03-24",)):
    """One row per event and version. A and B share the slot, family and level but not the random draws."""
    cfg = config.load("synth")
    rng, rows = np.random.default_rng(cfg["seed"]), []
    for index, (split, n_days) in enumerate(cfg["days_per_split"].items()):
        rows += _split_rows(rng, split, index, split_days(split, exclude), n_days, cfg["versions"], cfg["seed"], split)
    return pd.DataFrame(rows)


def build_extension(exclude=("2023-03-24",)):
    """Extra TRAIN days (repair round 1 of protocol M1). No date of the first plan is used again."""
    cfg = config.load("extension")
    pool = split_days("TRAIN", {*exclude, *build_plan()["date"]})
    return pd.DataFrame(_split_rows(np.random.default_rng(cfg["seed"]), "TRAIN", 0, pool, cfg["train_days"], cfg["versions"], cfg["seed"], "EXTRA"))


def build_fake_breakout(exclude=("2023-03-24",)):
    """F8 on TEST days without any other planted event (protocol T1). Never used in training."""
    cfg = config.load("fake_breakout")
    pool = split_days(cfg["split"], {*exclude, *build_plan()["date"]})
    return pd.DataFrame(_split_rows(np.random.default_rng(cfg["seed"]), cfg["split"], 0, pool, cfg["days"], cfg["versions"], cfg["seed"], "F8", {FAKE_BREAKOUT: cfg["family"]}))


def build_december():
    """Protocol N2, section 4: coin-days with the two new patterns and other coin-days with the six known ones."""
    cfg, out = config.load("december"), []
    rng, pool = np.random.default_rng(cfg["seed"]), pd.date_range(cfg["first"], cfg["last"]).strftime("%Y-%m-%d").to_numpy()
    order = {s: rng.permutation(pool) for s in config.load("data")["symbols"]}
    first = 0
    for index, (name, families) in enumerate((("new", cfg["families"]), ("known", None))):
        n = cfg["days"][name]
        coin_days = sorted(((s, d) for s, days in order.items() for d in days[first:first + n]), key=lambda x: (x[1], x[0]))
        out += _split_rows(rng, "LIVE_T", index, None, len(coin_days), cfg["versions"], cfg["seed"], f"DEC-{name}", families, coin_days)
        first += n
    return pd.DataFrame(out)


def build_placebo():
    """The DEV events of version A once more, made so small that almost nothing is there (protocol T1, section 5)."""
    cfg, p = config.load("placebo"), build_plan()
    p = p[(p["split"] == cfg["split"]) & (p["version"] == "A")]
    return pd.concat([p.assign(version=v, strength=s, event_id=p["event_id"] + f"-{v}") for v, s in cfg["strength"].items()], ignore_index=True)


def settings_hash(extension=False):
    """Stamp of every injected file: it says which settings built it."""
    synth = config.load("synth")
    if extension in ("fake_breakout", "placebo", "december"):
        return sha256_config({"synth": synth, extension: config.load(extension)})
    return sha256_config({"synth": synth, "extension": config.load("extension")} if extension else synth)

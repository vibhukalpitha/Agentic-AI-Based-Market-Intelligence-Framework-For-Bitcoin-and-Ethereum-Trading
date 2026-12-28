"""Protocol M4: every month the models learn from the last 30 days of normal minutes, because the market changes.

The transformer and the graph networks go on from the month before; XGBoost, the autoencoder and the co-movement score are fitted again.
Half of the normal minutes is recent, half comes from TRAIN; the labelled events stay those of TRAIN. No minute of the month itself is used.
"""
import logging
import shutil
import time

import numpy as np
import pandas as pd

from c03.common import config, paths
from c03.common.hashing import sha256_config
from c03.features.trade_features import feature_names
from c03.models import relations, torch_tools, train, unseen
from c03.models.base import read_json, write_json

log = logging.getLogger("c03.models")
MAIN = ("autoencoder", "xgboost", "sequence_transformer", *relations.CLASSES)
LEFT_OUT = ("xgboost", "sequence_transformer")                # the only ones that are shown manipulation families
GO_ON = ("sequence_transformer", "feature_graph", "feature_graph_no_edges")


def months(first, last):
    """First days of the months that touch a period, counted from the start of DEV. (`every`: a number of days instead of `month`, for tests.)"""
    begin, every = config.load("splits")["splits"]["DEV"]["start"], config.load("refresh")["every"]
    starts = pd.date_range(begin, last, freq="MS" if every == "month" else f"{every}D").strftime("%Y-%m-%d").tolist()
    if starts[0] != begin:
        raise ValueError("DEV has to start with a month")
    return [m for m, after in zip(starts, starts[1:] + ["9999"]) if after > first]


def month_of(dates, starts):
    """The month (its first day) of every date; dates before the first month belong to it."""
    starts = np.array(starts)
    return starts[np.searchsorted(starts, np.asarray(dates).astype(str), side="right").clip(1) - 1]


def settings():
    return sha256_config({"m2": unseen.settings(), "m3": relations.settings(), "refresh": config.load("refresh")})


def folder(month, name, seed, left_out=None):
    return paths.models_dir() / "m4" / month / (f"without_{left_out}" if left_out else "main") / f"{name}_s{seed}"


def seeds(name):
    return config.load("models")["seeds"] if name in train.MAIN else config.load("unseen")["seeds"] if name == "sequence_transformer" else relations.seeds(name)


def load_class(name, place):
    if name in relations.CLASSES:
        return relations.CLASSES[name].load(place)
    return unseen.CLASSES[name].load(place) if name in unseen.CLASSES else train.detector_class(name).load(place)


def is_ready(place):
    return (place / "manifest.json").exists() and read_json(place, "manifest.json")["settings"] == settings()


def load(month, name, seed, left_out=None):
    f = folder(month, name, seed, left_out)
    if not is_ready(f):
        raise ValueError(f"{f} is missing or was trained with other settings: run `models refresh`")
    return load_class(name, f)


class Recent:
    """The real minutes of both symbols in the days before a month."""

    def __init__(self, month, leave_out=()):
        """leave_out: [(symbol, first, last)] times that must not count as normal, e.g. confirmed manipulation."""
        start = pd.Timestamp(month, tz="UTC")
        first, parts, ends = start - pd.Timedelta(days=config.load("refresh")["recent_days"]), [], []
        for symbol in config.load("data")["symbols"]:
            t = pd.read_parquet(paths.data_dir() / "features" / f"{symbol}.parquet", filters=[("ts_utc", ">=", first - pd.Timedelta(hours=2)), ("ts_utc", "<", start)])
            z = t[feature_names()].to_numpy(np.float32, copy=True)                   # new pandas gives a read-only view
            for s, a, b in leave_out:
                if s == symbol:
                    z[((t["ts_utc"] >= a) & (t["ts_utc"] <= b)).to_numpy()] = np.nan
            ends.append(np.flatnonzero((t["ts_utc"] >= first).to_numpy()) + sum(map(len, parts)))
            parts.append(z)
        self.x, self._ends = np.concatenate(parts), np.concatenate(ends)
        self._bad = np.r_[0, np.cumsum(np.isnan(self.x).any(axis=1))]
        self._start = np.repeat(np.r_[0, np.cumsum([len(p) for p in parts])[:-1]], [len(p) for p in parts])

    def ends(self, minutes):
        """Newest rows of stretches without a missing minute."""
        e = self._ends[self._ends - minutes + 1 >= self._start[self._ends]]
        return e[self._bad[e + 1] == self._bad[e - minutes + 1]]

    def windows(self, ends, minutes):
        return self.x[np.asarray(ends)[:, None] + np.arange(1 - minutes, 1)]


def pick(rng, rows, n):
    return rng.choice(rows, n, replace=n > len(rows))


def fit_windows(run, recent, name, seed, minutes, left_out, rng):
    """XGBoost and the autoencoder as in M1, but half of the clean minutes of BTC and ETH is replaced by recent ones."""
    cls, i = train.detector_class(name), run.data.info
    ends, y, w, date = run.data.training_set(run.train_days, minutes, run.version, drop_family=left_out, supervised=cls.supervised, stress=run.cfg["data"]["stress_arms"][run.arm])
    x = run.data.windows(ends, minutes)
    clean = np.flatnonzero(i["clean"].to_numpy()[ends] & (y is None or y == 0))
    swap = np.sort(rng.permutation(clean)[: len(clean) // 2])
    new = pick(rng, recent.ends(minutes), len(swap))
    x[swap] = recent.windows(new, minutes)
    group = np.unique(date, return_inverse=True)[1]
    group[swap] = group.max() + 1 + new // 1440                               # validation by whole days, as in M1
    val = group % run.cfg["data"]["validation_every"] == 0
    part = lambda a, m: None if a is None else a[m]
    return cls().fit(x[~val], part(y, ~val), part(w, ~val), x[val], part(y, val), part(w, val), seed)


def go_on(data, recent, name, seed, month, left_out, before, rng, known):
    """Some more training steps from the state of the month before."""
    m, cfg, n = load_class(name, before), config.load("refresh"), len(data.x)
    x = np.nan_to_num(np.concatenate([data.x, recent.x]))
    fresh = recent.ends(m.minutes)
    draw_seed = seed + 10 * int(month.replace("-", ""))
    if name == "sequence_transformer":
        if left_out not in known:
            known[left_out] = unseen.stretches(data, left_out)            # the same for every month
        pools, label, weight = known[left_out]
        pools = {**pools, "normal": np.r_[pick(rng, pools["normal"], len(fresh)), fresh + n]}
        extra = np.zeros(len(recent.x), np.float32)
        return m.fit_sequences(x, pools, np.r_[label, extra], np.r_[weight, extra + 1], draw_seed, steps=cfg["steps"])
    old = pick(rng, data.usable_stretches(data.clean_minutes(split="TRAIN"), m.minutes), len(fresh))
    rows = np.concatenate([data.rows_of(old, m.minutes), (fresh + n)[:, None] + np.arange(1 - m.minutes, 1)])
    return m.fit_sequences(x, rows, draw_seed, steps=cfg["steps"])


def fit_comovement(data, recent, rng):
    m = relations.Comovement()
    n = config.load("relations")["comovement"]["windows"] // 2
    old = pick(rng, data.usable_stretches(data.clean_minutes(split="TRAIN"), m.minutes), n)
    return m.fit(np.concatenate([data.x[data.rows_of(old, m.minutes)], recent.windows(pick(rng, recent.ends(m.minutes), n), m.minutes)]))


def jobs_of(month, planted, names, families):
    """[(detector, seed, family left out)] of one month. Models without one family are only needed where planted events are scored;
    those that go on from the month before are also trained in the months between."""
    jobs = [(n, s, None) for n in MAIN if n in names for s in seeds(n)]
    here = any(month in months(*p) for p in planted)
    later = any(month <= last for _, last in planted)
    return jobs + [(n, seeds(n)[0], f) for n in LEFT_OUT for f in families if here or (later and n in GO_ON)]


def train_all(data, last, planted, names=MAIN):
    """All months from the start of DEV, oldest first; finished ones are kept. planted: [(first, last)] periods with planted events that are scored."""
    root = train.round_folder()
    result = read_json(root, "result_M1.json")
    run, families = train.Run(data, root, result["arm"]), sorted(data.family.dropna().unique())
    begin = months(config.load("splits")["splits"]["DEV"]["start"], last)                        # the chain always starts after TRAIN
    known = {}
    for k, month in enumerate(begin):
        jobs = [j for j in jobs_of(month, planted, names, families) if not is_ready(folder(month, *j))]
        if not jobs:
            continue
        recent, t_month = Recent(month), time.time()
        for name, seed, left_out in jobs:
            f, t0 = folder(month, name, seed, left_out), time.time()
            if f.exists():
                shutil.rmtree(f)
            rng = np.random.default_rng([seed, int(month.replace("-", "")), 41])
            if name in GO_ON:
                static = (relations if name in relations.CLASSES else unseen).folder(name, seed, *([left_out] if name == "sequence_transformer" else []))
                before = folder(begin[k - 1], name, seed, left_out) if k else static
                if k and not is_ready(before):
                    raise ValueError(f"{before} is missing: the months are trained one after the other")
                m = go_on(data, recent, name, seed, month, left_out, before, rng, known)
            elif name == "comovement":
                m = fit_comovement(data, recent, rng)
            else:
                m = fit_windows(run, recent, name, seed, result["window_minutes"], left_out, rng)
            m.save(f)
            write_json(f, "manifest.json", {"detector": name, "seed": seed, "month": month, "left_out": left_out, "settings": settings(), "seconds": round(time.time() - t0, 1)})
        log.info("%s: %d models up to date on %s in %.0f s", month, len(jobs), torch_tools.device(), time.time() - t_month)

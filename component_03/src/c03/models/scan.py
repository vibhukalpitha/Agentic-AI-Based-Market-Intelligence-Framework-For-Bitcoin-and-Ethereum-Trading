"""Protocol M5: four simple statistics of the last minutes against normal minutes. No manipulation and no disturbance is ever shown to it.

  relations  is this minute unusual once the usual relations between the features are removed?
  size       is this minute large in many features?
  drift      do a few features lean to one side for 20 minutes?
  change     do the last 10 minutes differ from the hour before?
Each is ranked among normal minutes; the score is the largest rank.
"""
import shutil
from pathlib import Path

import numpy as np

from c03.common import config, paths
from c03.common.hashing import sha256_config
from c03.models import train
from c03.models.base import Detector, read_json, squash, write_json
from c03.scoring.fusion import TailRank

STATISTICS = ("relations", "size", "drift", "change")


class Scan(Detector):
    name = "scan"
    supervised = False

    def __init__(self):
        self.cfg = config.load("scan")
        self.minutes = self.cfg["minutes"]

    def _views(self, x):
        """[n, minutes, features] -> the newest minute, the drift mean and the change."""
        x, k = squash(x).astype(np.float32), self.cfg["change"]
        return {"now": x[:, -1], "drift": x[:, -self.cfg["drift"]:].mean(axis=1), "change": x[:, -k:].mean(axis=1) - x[:, :-k].mean(axis=1)}

    def fit(self, x, y=None, w=None, x_val=None, y_val=None, w_val=None, seed=0):
        parts = [self._views(x[k:k + 10_000]) for k in range(0, len(x), 10_000)]
        views, self.usual = {n: np.concatenate([p[n] for p in parts]) for n in parts[0]}, {}
        for n, v in views.items():
            mean, std = v.mean(axis=0), v.std(axis=0) + 1e-6
            value, vector = np.linalg.eigh(np.cov(((v - mean) / std).T) + self.cfg["noise"] * np.eye(v.shape[1]))
            self.usual[n] = {"mean": mean, "std": std, "free": (vector / np.sqrt(value)) @ vector.T}
        self.rank = {n: TailRank.fit(s) for n, s in self._statistics(views).items()}
        return self

    def _statistics(self, views):
        z = {n: (v - self.usual[n]["mean"]) / self.usual[n]["std"] for n, v in views.items()}
        largest = np.sort(np.abs(z["drift"]), axis=1)[:, -self.cfg["drift_features"]:]
        distance = lambda n: ((z[n] @ self.usual[n]["free"]) ** 2).mean(axis=1)
        return {"relations": distance("now"), "size": (z["now"] ** 2).mean(axis=1), "drift": largest.mean(axis=1), "change": distance("change")}

    def parts(self, x):
        """Rank of every statistic, for explanations."""
        out = [self._statistics(self._views(x[k:k + 10_000])) for k in range(0, len(x), 10_000)]
        return {n: self.rank[n](np.concatenate([o[n] for o in out])) for n in STATISTICS} if out else {n: np.empty(0) for n in STATISTICS}

    def score(self, x):
        return np.max(list(self.parts(x).values()), axis=0)

    def save(self, folder):
        Path(folder).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(folder) / "normal.npz", **{f"{n}.{k}": v for n, u in self.usual.items() for k, v in u.items()},
                            **{f"rank.{n}.{k}": getattr(r, k) for n, r in self.rank.items() for k in ("x", "r")})

    @classmethod
    def load(cls, folder):
        m = cls()
        with np.load(Path(folder) / "normal.npz") as f:
            m.usual = {n: {k: f[f"{n}.{k}"] for k in ("mean", "std", "free")} for n in ("now", "drift", "change")}
            m.rank = {n: TailRank(f[f"rank.{n}.x"], f[f"rank.{n}.r"]) for n in STATISTICS}
        return m


def folder(month=None):
    return paths.models_dir() / "m5" / (month or "static") / "scan_s0"


def settings():
    """The scan of a month also depends on the days of the refresh."""
    r = config.load("refresh")
    return sha256_config({"m1": train.settings(), "scan": config.load("scan"), "refresh": {k: r[k] for k in ("every", "recent_days")}})


def load(month=None):
    f = folder(month)
    if not (f / "manifest.json").exists() or read_json(f, "manifest.json")["settings"] != settings():
        raise ValueError(f"{f} is missing or was fitted with other settings: run `models scan`")
    return Scan.load(f)


def fit(data, month=None, recent=None):
    """Normal TRAIN minutes; for a month half of them come from the days just before it."""
    from c03.models import refresh
    m, rng = Scan(), np.random.default_rng([int((month or "0").replace("-", "")), 47])
    n = config.load("scan")["windows"]
    train_rows = data.usable_stretches(data.clean_minutes(split="TRAIN"), m.minutes)
    old = np.sort(rng.choice(train_rows, min(n // 2 if month else n, len(train_rows)), replace=False))
    x = data.x[data.rows_of(old, m.minutes)]
    if month:
        recent = recent or refresh.Recent(month)
        x = np.concatenate([x, recent.windows(refresh.pick(rng, recent.ends(m.minutes), len(old)), m.minutes)])
    return m.fit(x)


def fit_all(data, first, last):
    """The scan of TRAIN and of every month of a period; finished ones are kept."""
    from c03.models import refresh
    done = 0
    for month in [None, *refresh.months(first, last)]:
        f = folder(month)
        if (f / "manifest.json").exists() and read_json(f, "manifest.json")["settings"] == settings():
            continue
        if f.exists():
            shutil.rmtree(f)
        fit(data, month).save(f)
        write_json(f, "manifest.json", {"detector": "scan", "month": month, "settings": settings()})
        done += 1
    return done

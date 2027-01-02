"""The closest known pattern of a moment, or none (protocol N1). Boosted trees with conformal p-values per pattern."""
from pathlib import Path

import numpy as np

from c03.common import config
from c03.models.base import read_json, squash, write_json

NONE = "none"
NO_MATCH = "No clear match"


def classes():
    return [*config.load("pattern")["labels"], NONE]


def look_back():
    return config.load("pattern")["look_back"]["long"]


def describe(windows, minute):
    """[n, inputs] summary of the last hour of normalised features; minute = integer minutes since 1970 of the newest minute."""
    c, x = config.load("pattern")["look_back"], squash(np.asarray(windows, np.float32)[:, -look_back():])
    hour = 2 * np.pi * (np.asarray(minute) % 1440) / 1440
    middle = x[:, -c["middle"]:]
    parts = [x[:, -c[n]:].mean(axis=1) for n in ("last", "short", "middle", "long")]
    return np.concatenate([*parts, middle.max(axis=1), middle.min(axis=1), np.sin(hour)[:, None], np.cos(hour)[:, None]], axis=1).astype(np.float32)


def closeness(p):
    """Per class: how much more likely than the best other class (log ratio)."""
    log = np.log(np.maximum(p, 1e-9))
    best = np.sort(log, axis=1)
    other = np.where(log == best[:, -1:], best[:, -2:-1], best[:, -1:])
    return log - other


def day_folds(dates, folds):
    """Fold of every row; all rows of a day are in the same one."""
    days = np.unique(dates)
    order = np.random.default_rng(0).permutation(len(days)) % folds
    return order[np.searchsorted(days, dates)]


class Namer:
    def __init__(self, boosters, held):
        """held: per fold a table [row] (class number, closeness to the own class, weight; the weights of an event add up to 1)."""
        self.boosters, self.held, self.classes = boosters, held, classes()

    @classmethod
    def fit(cls, x, family, event, dates, leave_out=None):
        """family: name per row ("none" for untouched minutes); event: rows with the same id are one event."""
        import xgboost
        cfg, names = config.load("pattern"), classes()
        keep = np.asarray(family, object) != leave_out
        x, event, dates = x[keep], np.asarray(event)[keep], np.asarray(dates)[keep]
        y = np.array([names.index(f) for f in np.asarray(family, object)[keep]])
        _, at, size = np.unique(event, return_inverse=True, return_counts=True)
        per_event = 1 / size[at]
        total = np.bincount(y, per_event, len(names))
        fold = day_folds(dates, cfg["folds"])
        t = cfg["trees"]
        params = {k: v for k, v in t.items() if k != "rounds"} | {"objective": "multi:softprob", "num_class": len(names), "tree_method": "hist", "seed": 0}
        boosters, held = [], []
        for k in range(cfg["folds"]):
            a, b = fold != k, fold == k
            w = per_event / total[y]
            boosters.append(xgboost.train(params, xgboost.QuantileDMatrix(x[a], y[a], weight=w[a] * a.sum() / w[a].sum()), t["rounds"]))
            c = closeness(cls._predict(boosters[-1], x[b]))
            held.append(np.c_[y[b], c[np.arange(b.sum()), y[b]], per_event[b]])
        return cls(boosters, held)

    @staticmethod
    def _predict(booster, x):
        import xgboost
        return booster.predict(xgboost.DMatrix(x))

    def table(self, x):
        """(probability, p-value) per row and class. Small p-value: unlike the events of this class that the trees did not see."""
        p, less = np.zeros((len(x), len(self.classes))), np.ones((len(x), len(self.classes)))
        n = np.ones(len(self.classes))
        for booster, held in zip(self.boosters, self.held):
            q = self._predict(booster, x)
            p += q / len(self.boosters)
            c = closeness(q)
            for j in range(len(self.classes)):
                own = held[held[:, 0] == j]
                order = np.argsort(own[:, 1])
                weight = np.r_[0, np.cumsum(own[order, 2])]
                less[:, j] += weight[np.searchsorted(own[order, 1], c[:, j], side="right")]
                n[j] += weight[-1]
        value = less / n
        value[:, n <= 1] = 0                                                   # a class without examples is never an answer
        return p, value

    def closest(self, x):
        """The likeliest pattern, always one of the known ones."""
        return np.array(self.classes[:-1], object)[self.table(x)[0][:, :-1].argmax(axis=1)]

    def name(self, x, alpha):
        """Name of the pattern, or None: exactly one class may be left, and it has to be a pattern."""
        return names_at(self.table(x)[1], alpha)

    def save(self, folder, about):
        Path(folder).mkdir(parents=True, exist_ok=True)
        for k, b in enumerate(self.boosters):
            b.save_model(Path(folder) / f"trees_{k}.json")
        np.savez(Path(folder) / "held.npz", **{f"f{k}": h for k, h in enumerate(self.held)})
        write_json(folder, "manifest.json", about | {"classes": self.classes, "folds": len(self.boosters)})

    @classmethod
    def load(cls, folder):
        import xgboost
        about, boosters = read_json(folder, "manifest.json"), []
        if about["classes"] != classes():
            raise ValueError("the patterns in configs/pattern.yaml changed after the training")
        for k in range(about["folds"]):
            boosters.append(xgboost.Booster())
            boosters[-1].load_model(Path(folder) / f"trees_{k}.json")
        with np.load(Path(folder) / "held.npz") as f:
            return cls(boosters, [f[f"f{k}"] for k in range(about["folds"])])


def names_at(values, alpha):
    """One name per row, or None. Without a released level (alpha None) nothing gets a name."""
    if alpha is None:
        return np.full(len(values), None, object)
    left = values > alpha
    one = (left.sum(axis=1) == 1) & ~left[:, -1]
    return np.array([classes()[i] if o else None for i, o in zip(left.argmax(axis=1), one)], object)


def label(name):
    return NO_MATCH if name is None else f"{config.load('pattern')['labels'][name]} pattern"


def asked_minute(p, alert):
    """Which minute of an alert is named: the ALERT minute with the smallest p-value, the first one if several are equal."""
    p, alert = np.asarray(p, float), np.asarray(alert, bool)
    return int(np.argmin(np.where(alert & ~np.isnan(p), p, np.inf)))

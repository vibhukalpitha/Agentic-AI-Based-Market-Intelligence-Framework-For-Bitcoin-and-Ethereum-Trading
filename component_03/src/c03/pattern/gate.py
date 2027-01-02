"""Version 2 of the names (protocol N2): refuse a name for a moment that is unlike all known events of that pattern."""
import numpy as np
import pandas as pd

from c03.common import config
from c03.pattern import namer as naming
from c03.pattern.namer import NONE


def mixtures(x, t, seed=0):
    """Moments that are none of the known patterns: an event in which a random part of the features comes from another pattern of the same day.

    The idea of placeholders for unknown classes (Zhou et al., CVPR 2021), here with the features of two planted events.
    """
    t, rng = t.reset_index(drop=True), np.random.default_rng(seed)
    family, date = t["family"].to_numpy(object), t["date"].to_numpy()
    rows = {d: np.flatnonzero((date == d) & (family != NONE)) for d in np.unique(date[family != NONE])}
    planted, n = np.flatnonzero(family != NONE), int((family == NONE).sum())
    a = rng.choice(planted, n)
    b = np.full(n, -1)
    for i, k in enumerate(a):
        other = rows[date[k]][family[rows[date[k]]] != family[k]]
        if len(other):
            b[i] = rng.choice(other)
    a, b = a[b >= 0], b[b >= 0]
    features = (x.shape[1] - 2) // 6                                                     # six summaries per feature, then the hour
    out = x[a].copy()
    for i in range(len(a)):
        take = rng.permutation(features)[: rng.integers(features // 3, 2 * features // 3 + 1)]
        cols = (take[:, None] + features * np.arange(6)).ravel()
        out[i, cols] = x[b[i], cols]
    return out, pd.DataFrame({"minute": t["minute"].to_numpy()[a], "family": NONE, "event": [f"mixed-{i}" for i in range(len(a))], "date": date[a]})


def fit_trees(x, t, mixed, leave_out=None):
    """The trees of protocol N1; `mixed`: with mixtures as further examples of "none"."""
    t = t.reset_index(drop=True)
    keep = (t["family"] != leave_out).to_numpy()
    x, t = x[keep], t[keep].reset_index(drop=True)                                       # a mixture never holds a part of a pattern that is left out
    if mixed:
        more, rows = mixtures(x, t)
        x, t = np.concatenate([x, more]), pd.concat([t, rows], ignore_index=True)
    return naming.Namer.fit(x, t["family"], t["event"], t["date"])


class Distance:
    """Distance to the nearest known events of a pattern (Sun et al., ICML 2022), as a conformal p-value over whole days."""

    def __init__(self, parts):
        """parts: {family: (rows, event number of each row, fold of each row, held-out distance of each row)}; rows are on the common scale."""
        self.parts = parts

    @classmethod
    def fit(cls, x, t, seed=0):
        c, t, rng = config.load("version2")["names"], t.reset_index(drop=True), np.random.default_rng(seed)
        fold = naming.day_folds(t["date"].to_numpy(), config.load("pattern")["folds"])
        known = np.flatnonzero((t["family"] != NONE).to_numpy())
        order = pd.Series(known[rng.permutation(len(known))])
        pick = np.sort(order.groupby(t["event"].to_numpy()[order]).head(c["rows_per_event"]).to_numpy())
        parts = {}
        for f in sorted(set(t["family"].iloc[pick])):
            at = pick[(t["family"].iloc[pick] == f).to_numpy()]
            rows, event, g = x[at].astype(np.float32), pd.factorize(t["event"].iloc[at])[0], fold[at]
            held = np.full(len(at), np.inf)
            for k in np.unique(g):
                held[g == k] = nearest(rows[g == k], rows[g != k], event[g != k], c["neighbours"])
            parts[f] = (rows, event, g, held)
        return cls(parts)

    def save(self, file):
        np.savez(file, **{f"{f}_{n}": v for f, part in self.parts.items() for n, v in zip(("rows", "event", "fold", "held"), part)})

    @classmethod
    def load(cls, file):
        with np.load(file) as x:
            return cls({f: tuple(x[f"{f}_{n}"] for n in ("rows", "event", "fold", "held")) for f in sorted({k.rsplit("_", 1)[0] for k in x.files})})

    def p_value(self, x, family):
        """How usual is the distance of each row to the events of its family? Small = unlike them."""
        out, c = np.zeros(len(x)), config.load("version2")["names"]
        for f in set(family):
            if f not in self.parts:
                continue
            mine, (rows, event, g, held) = np.flatnonzero(family == f), self.parts[f]
            weight = 1 / np.bincount(event)[event]                                       # every event counts once
            above = np.ones(len(mine))
            for k in np.unique(g):                                                       # compared with the same number of known events as the held-out rows
                d = nearest(x[mine], rows[g != k], event[g != k], c["neighbours"])
                own = np.argsort(held[g == k])
                total = np.r_[0, np.cumsum(weight[g == k][own])]
                above += total[-1] - total[np.searchsorted(held[g == k][own], d, side="left")]
            out[mine] = above / (1 + weight.sum())
        return out


def nearest(x, rows, event, k):
    """Mean distance to the k nearest different events."""
    out = np.full(len(x), np.inf)
    n = len(np.unique(event))
    if not n:
        return out
    number = np.unique(event, return_inverse=True)[1]
    order = np.argsort(number, kind="stable")
    first = np.r_[0, np.flatnonzero(np.diff(number[order])) + 1]
    rows, square = rows[order], (rows[order] ** 2).sum(axis=1)
    for lo in range(0, len(x), 512):
        q = x[lo:lo + 512].astype(np.float32)
        d = np.maximum((q ** 2).sum(axis=1)[:, None] + square - 2 * q @ rows.T, 0)
        per_event = np.sqrt(np.minimum.reduceat(d, first, axis=1))
        out[lo:lo + 512] = np.sort(per_event, axis=1)[:, : min(k, n)].mean(axis=1)
    return out


def names(values, x, distance, alpha, strange, known=None):
    """Names of protocol N1, without those of moments that are strange for their pattern. known: p-values of the distance, if they were computed before."""
    given = naming.names_at(values, alpha)
    has = np.array([n is not None for n in given], bool)
    if strange and has.any():
        p = distance.p_value(x[has], given[has]) if known is None else known(given)[has]
        given[np.flatnonzero(has)[p <= strange]] = None
    return given

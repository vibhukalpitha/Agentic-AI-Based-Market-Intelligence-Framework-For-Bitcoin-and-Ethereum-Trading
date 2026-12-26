"""From detector scores to one fused score: rank among normal minutes, then a weighted sum (protocol S4, sections 1 to 3)."""
import numpy as np
import pandas as pd


class TailRank:
    """r = -log10(share of normal minutes with a score at least as high), after Kriegel et al. 2011.

    Stored as at most 400 points and read by interpolation. Above the largest normal score r keeps rising, by at most 1.
    """

    def __init__(self, x, r):
        self.x, self.r = np.asarray(x, float), np.asarray(r, float)

    @classmethod
    def fit(cls, normal_scores):
        s = np.sort(np.asarray(normal_scores, float))[::-1]
        k = np.unique(np.geomspace(1, len(s), 400).astype(int))
        table = pd.DataFrame({"x": s[k - 1], "r": -np.log10(k / len(s))}).groupby("x").r.min()       # ties share the larger group
        return cls(table.index.to_numpy(), table.to_numpy())

    def __call__(self, scores):
        s = np.asarray(scores, float)
        out = np.interp(s, self.x, self.r)
        low = np.interp(self.r[-1] - 1, self.r, self.x)                        # score that is 10 times as common as the largest
        step = max(self.x[-1] - low, 1e-9)
        out = np.where(s > self.x[-1], self.r[-1] + np.minimum((s - self.x[-1]) / step, 1.0), out)
        return np.where(np.isnan(s), np.nan, out)

    def to_dict(self):
        return {"x": self.x.tolist(), "r": self.r.tolist()}


def fuse(ranks, weights):
    """Weighted sum: every detector's share of the score is exact, which the explanations use."""
    return sum(w * ranks[name] for name, w in weights.items())


def mean_weights(inputs):
    return {n: 1 / len(inputs) for n in inputs}


def event_weights(event_id, positive_share):
    """Every event weighs the same; all events together have `positive_share` of the total."""
    ids = pd.Series(np.asarray(event_id, object))
    y = ids.notna().to_numpy()
    w = np.ones(len(ids))
    w[y] = 1 / ids[y].map(ids[y].value_counts()).to_numpy(float)
    w[y] *= positive_share / w[y].sum()
    w[~y] *= (1 - positive_share) / w[~y].sum()
    return w


def fit_stacker(ranks, inputs, event_id, positive_share):
    """Logistic regression with weights >= 0 (Wolpert 1992). The intercept only shifts the score and is dropped."""
    from scipy.optimize import minimize
    x, y = np.column_stack([ranks[n] for n in inputs]), pd.Series(np.asarray(event_id, object)).notna().to_numpy(float)
    w = event_weights(event_id, positive_share)

    def loss(b):
        m = x @ b[:-1] + b[-1]
        p = 1 / (1 + np.exp(-np.clip(m, -500, 500)))
        g = w * (p - y)
        return float((w * (np.logaddexp(0, m) - y * m)).sum()), np.r_[x.T @ g, g.sum()]

    fit = minimize(loss, np.r_[np.full(len(inputs), 0.5), -2.0], jac=True, method="L-BFGS-B", bounds=[(0, None)] * len(inputs) + [(None, None)])
    b = fit.x[:-1]
    if b.sum() <= 0:
        raise ValueError("the stacker found no useful detector")
    return {n: float(v) for n, v in zip(inputs, b / b.sum())}


def out_of_fold_ranks(table, detectors, minutes):
    """Ranks of the out-of-fold scores. Every fold has its own models, so it has its own normal minutes as reference."""
    t = table.copy()
    for n in detectors:
        seeds = [c for c in t if c.startswith(f"{n}_s")]
        t[n] = t[seeds].mean(axis=1) if seeds else t[n]
        for _, g in t.groupby("fold"):
            t.loc[g.index, n] = TailRank.fit(g.loc[g.version == "", n].dropna())(g[n])
    t["date"] = t.ts_utc.dt.strftime("%Y-%m-%d")
    y = t.event_id.notna()
    near = y.astype(int).groupby([t.version, t.symbol, t.date]).transform(lambda s: s.rolling(minutes, min_periods=1).max()).astype(bool) & (t.version != "")
    return t[(y | ~(near | t["tail"].astype(bool))) & t[list(detectors)].notna().all(axis=1)]

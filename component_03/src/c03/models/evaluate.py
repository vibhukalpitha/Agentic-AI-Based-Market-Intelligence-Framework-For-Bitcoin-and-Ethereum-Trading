"""Event recall at a fixed number of false episodes per day. No point adjustment."""
import numpy as np
import pandas as pd

from c03.common import config


def episodes(alert_positions, gap):
    """Number of alert groups; alerts at most `gap` minutes apart belong together."""
    p = np.asarray(alert_positions)
    return 0 if len(p) == 0 else 1 + int((np.diff(p) > gap).sum())


def threshold(scores, positions, n_days, per_day, gap):
    """Lowest limit (score > limit = alert) that keeps the clean minutes within the budget."""
    allowed = per_day * n_days
    order = np.sort(scores)[::-1]
    count = lambda k: episodes(positions[scores > order[k]], gap)
    lo, hi = 0, 1                                   # number of alert minutes: lo is always within the budget
    while hi < len(order) and count(hi) <= allowed:         # grow from the top: with almost every minute an alert, episodes merge into few
        lo, hi = hi, hi * 2
    hi = min(hi, len(order)) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count(mid) <= allowed:
            lo = mid
        else:
            hi = mid - 1
    return float(order[lo])


def detected(events, minute_scores, limit, grace):
    """(found, delay in minutes) per event. minute_scores maps (symbol, date) -> 1440 scores with NaN gaps."""
    found, delay = np.zeros(len(events), bool), np.full(len(events), np.nan)
    for i, e in enumerate(events.itertuples()):
        s = minute_scores[(e.symbol, e.date)][e.start_minute:e.end_minute + grace]
        hit = np.flatnonzero(s > limit)
        if len(hit):
            found[i], delay[i] = True, hit[0]
    return found, delay


def bootstrap_days(values, days, n, seed=0):
    """95% interval of the mean of `values` when whole days are redrawn."""
    g = pd.DataFrame({"v": np.asarray(values, float), "d": days}).groupby("d").v.agg(["sum", "size"]).to_numpy()
    pick = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    means = g[pick, 0].sum(axis=1) / g[pick, 1].sum(axis=1)
    return [round(float(q), 3) for q in np.quantile(means, [0.025, 0.975])]


def summary(found, events, n_boot):
    """found: [seeds, events] of 0/1."""
    mean = np.asarray(found, float).mean(axis=0)
    by = lambda c: {k: round(float(mean[(events[c] == k).to_numpy()].mean()), 3) for k in sorted(events[c].unique())}
    return {"recall": round(float(mean.mean()), 3), "ci95": bootstrap_days(mean, events["date"], n_boot), "by_family": by("family"), "by_level": by("level")}


def evaluation_settings():
    return config.load("models")["evaluation"]

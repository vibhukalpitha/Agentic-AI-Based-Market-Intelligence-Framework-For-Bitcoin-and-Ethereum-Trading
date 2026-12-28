"""What goes along with the impact of an alert (protocol R1): the evidence level (H-R2), and spread and depth on the order-book days (H-R4).

Everything is read from the stored scores, bars and order-book days; no model is needed.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from c03.common import config
from c03.impact import measure, run, survival
from c03.scoring import integrity
from c03.scoring.fusion import TailRank
from c03.uncertainty import evidence


# ------------------------------------------------------------------ evidence level (H-R2)
def evidence_levels(symbol, first, last):
    """Evidence level of every scored minute, as the live service gives it."""
    t, score = run.read_scores(symbol, first, last, everything=True), integrity.active()
    inputs = [n for c in score["candidates"][score["chosen"]]["channels"] for n in c]
    stored_as_ranks = "adopted" in score                                       # only the refreshed score is stored as ranks
    ranks = {n: t[n].to_numpy(float) if stored_as_ranks else TailRank(**score["rank"][n])(t[n].to_numpy(float)) for n in inputs}
    checks = evidence.checks(t["p"].to_numpy(), t["state"], ranks, run.clean_minutes(symbol, t["ts_utc"], first, last))
    return pd.Series(evidence.level(checks), index=pd.DatetimeIndex(t["ts_utc"])).where((t["state"] == "ALERT").to_numpy())


def add_evidence(alerts, split):
    """The highest level among the ALERT minutes of every alert."""
    s, out = config.load("splits")["splits"][split], pd.Series(None, index=alerts.index, dtype=object)
    for symbol, g in alerts.groupby("symbol"):
        level = evidence_levels(symbol, s["start"], s["end"])
        for i, a, b in g[["start", "end"]].itertuples(name=None):
            out[i] = evidence.highest(level.loc[a:b].dropna())
    return alerts.assign(evidence=out)


def correlation(a, b):
    """Spearman's rank correlation; NaN when one side never changes."""
    a, b = rankdata(a), rankdata(b)
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and np.ptp(a) and np.ptp(b) else np.nan


def with_evidence(alerts):
    """H-R2, and what is shown beside it: the same with the mean instead of the peak (a long alert has more chances for both a high peak and a high level)."""
    names, horizon = config.load("impact")["indicators"], config.load("impact")["recovery"]["horizon_minutes"]
    mean = np.log(alerts[[f"level_{n}" for n in names]]).mean(axis=1, skipna=False).to_numpy()
    grade = alerts["evidence"].map({n: k for k, n in enumerate(evidence.LEVELS)}).to_numpy(float)
    out, date = {}, run.dates(alerts)
    for key, v in (("peak", alerts["size"].to_numpy(float)), ("mean", mean)):
        ok = np.isfinite(v)
        x, g = v[ok], grade[ok]
        ci = run.interval(lambda i: correlation(g[i], x[i]), date[ok]) if np.isfinite(correlation(g, x)) else [np.nan, np.nan]
        out[key] = {"n": int(ok.sum()), "rank_correlation": round(correlation(g, x), 3), "ci95": ci}
    by = {n: {"alerts": len(g), "times_usual": round(float(np.exp(g["size"].median())), 2), "median_length": float(((g["end"] - g["start"]).dt.total_seconds() / 60 + 1).median()),
              "recovery": survival.summary(g["minutes"], g["recovered"], horizon)} for n in evidence.LEVELS if len(g := alerts[alerts["evidence"] == n])}
    return {**out, "by_level": by, "pass": bool(out["peak"]["ci95"][0] > 0)}


# ------------------------------------------------------------------ spread and depth (H-R4)
def book_minutes(symbol, date):
    """Middle values of a minute: spread in basis points, and what waits within 10 basis points on both sides."""
    from c03.orderbook import build
    cfg = config.load("orderbook")
    near = [f"depth_{s}_{b:g}" for s in ("bid", "ask") for b in cfg["bins_bp"] if b <= cfg["largest_within_bp"]]
    t = pd.read_parquet(build.file_of(symbol, date), columns=["ts_utc", "bid", "ask", *near])
    x = pd.DataFrame({"spread": 2e4 * (t["ask"] - t["bid"]) / (t["ask"] + t["bid"]), "depth": t[near].sum(axis=1, skipna=False)})
    return x.groupby(t["ts_utc"].dt.floor("min")).median()


def book_days(split):
    """Good order-book days inside a split of the score. The days of the order-book TEST stay closed."""
    from c03.orderbook import build
    s = config.load("splits")["splits"][split]
    return [(symbol, date) for part in ("TRAIN", "TUNE") for symbol, date in build.good_days(part) if s["start"] <= date <= s["end"]]


def with_book(split, length):
    """The alerts of the order-book days with all five indicators, beside random quiet moments of the same days. Only described."""
    c, s, days = config.load("impact"), config.load("splits")["splits"][split], book_days(split)
    names, horizon, rng, parts = [*c["indicators"], *c["book_indicators"]], c["recovery"]["horizon_minutes"], np.random.default_rng(c["seed"]), {"alerts": [], "quiet": []}
    for symbol in sorted({x for x, _ in days}):
        bars, scores = run.bars_and_state(symbol, s["start"], s["end"])
        at = pd.DatetimeIndex(bars["ts_utc"])
        book = pd.concat([book_minutes(symbol, d) for x, d in days if x == symbol]).reindex(at)
        there = np.isfinite(book[["spread", "depth"]]).all(axis=1).to_numpy()                                 # nothing is judged outside the order-book days
        x = measure.Series(at, measure.indicators(bars, book), (scores == "ALERT") & there, (scores != "NO_DATA") & there)
        ep = run.found_episodes(x)
        if not len(ep):
            continue
        parts["alerts"].append(run.table(x, symbol, *ep.T, length))
        parts["quiet"].append(run.table(x, symbol, *measure.pseudo_events(rng, x, np.diff(ep, axis=1).ravel() + 1, c["controls"]["per_event"] * len(ep)), length))
    if not parts["alerts"]:
        return {"days": len(days), "alerts": 0}
    keep = lambda t: t[np.isfinite(t[[f"peak_{n}" for n in names]]).all(axis=1)]                             # the first minutes of a day have no baseline
    t = {k: keep(pd.concat(v, ignore_index=True)) for k, v in parts.items()}
    show = lambda t, n: {"peak": round(float(t[f"peak_{n}"].median()), 2), "mean": round(float(t[f"level_{n}"].median()), 2), **survival.summary(t[f"minutes_{n}"], t[f"recovered_{n}"], horizon)}
    return {"days": len(days), "alerts": len(t["alerts"]), "quiet_moments": len(t["quiet"]), "indicators": {n: {k: show(v, n) for k, v in t.items() if len(v)} for n in names if len(t["alerts"])}}

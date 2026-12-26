"""From the fused score to p-value, state, episodes and the 0-100 Integrity Score (protocol S4, section 4)."""
import numpy as np
import pandas as pd

from c03.common import config

STATES = ("NORMAL", "WATCH", "ALERT", "NO_DATA")


def p_values(scores, minutes=None, min_share=None):
    """Conformal p-value against the past week of the same coin (Bates et al. 2023): (1 + #{past >= now}) / (1 + #past).

    `scores` holds consecutive minutes; NaN = no score. The result is NaN while less than half of the week is known.
    """
    cfg = config.load("scoring")
    w = minutes or cfg["reference_days"] * 1440
    need = (cfg["min_reference_share"] if min_share is None else min_share) * w
    s = pd.Series(np.asarray(scores, float))
    known = s.notna().astype(float).rolling(w + 1, min_periods=1).sum()               # the current minute and w before it
    below = s.rolling(w + 1, min_periods=1).rank(method="min") - 1
    p = (known - below) / known
    return p.where(s.notna() & (known - 1 >= need)).to_numpy()


def adaptive_level(p, level, step):
    """ACI (Gibbs and Candes 2021): the level falls after an alert and creeps up while there is none. Value before each minute."""
    out, a, gamma = np.empty(len(p)), level, step * level
    for i, v in enumerate(p):
        out[i] = a
        if v == v:
            a = min(max(a + gamma * (level - (v <= a)), 0.0), 10 * level)
    return out


def states(p, alert, watch):
    """`alert` and `watch` may be one number or one per minute."""
    p = np.asarray(p, float)
    out = np.select([np.isnan(p), p <= alert, p <= watch], ["NO_DATA", "ALERT", "WATCH"], "NORMAL")
    return out.astype(object)


def display_score(p, alert, watch, smallest=None):
    """0-100, linear in log10(p) between fixed points: p = 1 -> 100, watch level -> 70, alert level -> 40, smallest p -> 0."""
    bands = config.load("scoring")["display_score"]["colour_bands"]
    smallest = smallest or 1 / (config.load("scoring")["reference_days"] * 1440 + 1)
    p = np.asarray(p, float)
    x = np.log10([min(smallest, alert / 2), alert, watch, 1.0])
    return np.where(np.isnan(p), np.nan, np.interp(np.log10(np.where(np.isnan(p), 1, p)), x, [0, bands["alert_below"], bands["watch_below"], 100]))


def episodes(alert, gap):
    """[(first, last)] positions of alert groups; alerts at most `gap` minutes apart belong together."""
    at = np.flatnonzero(alert)
    if not len(at):
        return []
    cut = np.flatnonzero(np.diff(at) > gap)
    return list(zip(at[np.r_[0, cut + 1]].tolist(), at[np.r_[cut, len(at) - 1]].tolist()))


def budget_level(p_by_symbol, per_day, gap):
    """Largest ALERT level (steps of 0.0001, up to 0.02) before the clean days first exceed `per_day` episodes per symbol-day."""
    allowed, level = per_day * sum(np.isfinite(p).sum() for p in p_by_symbol) / 1440, None
    for k in range(1, 201):
        if sum(len(episodes(p <= k / 10_000, gap)) for p in p_by_symbol) > allowed:
            break
        level = k / 10_000
    if level is None:
        raise ValueError("no ALERT level meets the budget")
    return level


def pot_threshold(normal_scores, level, tail=0.02):
    """Peaks over threshold, the core of SPOT (Siffer et al. 2017): score exceeded with probability `level`."""
    from scipy.stats import genpareto
    s = np.asarray(normal_scores, float)
    s = s[np.isfinite(s)]
    t = np.quantile(s, 1 - tail)
    over = s[s > t] - t
    shape, _, scale = genpareto.fit(over, floc=0)
    return float(t + genpareto.isf(level * len(s) / len(over), shape, scale=scale))

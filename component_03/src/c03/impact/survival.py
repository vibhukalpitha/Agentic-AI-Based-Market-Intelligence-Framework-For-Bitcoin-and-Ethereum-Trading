"""Kaplan-Meier curve: how many markets are back to usual after so many minutes, with censored cases counted correctly."""
import numpy as np


def curve(minutes, recovered, horizon):
    """Share recovered by each minute 0..horizon. A censored case counts as at risk until it was last seen."""
    m, r = np.asarray(minutes, float), np.asarray(recovered, bool)
    ok = np.isfinite(m)
    m, r = m[ok].astype(int), r[ok]
    events = np.bincount(np.clip(m[r], 0, horizon), minlength=horizon + 1)[: horizon + 1]
    left = np.bincount(np.clip(m, 0, horizon + 1), minlength=horizon + 2)
    at_risk = len(m) - np.r_[0, np.cumsum(left)[:horizon]]
    still = np.cumprod(1 - np.divide(events, at_risk, out=np.zeros(horizon + 1), where=at_risk > 0))
    return 1 - still


def median(share):
    """First minute at which half has recovered; None if that never happens."""
    at = np.flatnonzero(np.asarray(share) >= 0.5)
    return int(at[0]) if len(at) else None


def summary(minutes, recovered, horizon):
    m, r = np.asarray(minutes, float), np.asarray(recovered, bool)
    ok = np.isfinite(m)
    share = curve(m, r, horizon)
    return {"n": int(ok.sum()), "median_recovery_minutes": median(share), "share_recovered": {str(k): round(float(share[k]), 3) for k in (15, 30, 60) if k <= horizon},
            "share_censored": round(float(1 - r[ok].mean()), 3) if ok.any() else None, "median_of_the_uncensored": float(np.median(m[ok & r])) if (ok & r).any() else None}

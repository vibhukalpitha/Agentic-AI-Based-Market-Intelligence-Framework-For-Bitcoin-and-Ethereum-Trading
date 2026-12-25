"""Protocol S-R1: do synthetic pumps look like real ones in the feature space of the models?"""
import datetime as dt

import numpy as np
import pandas as pd

from c03.data import barstore
from c03.features import normalise, trade_features

WINDOW = 5
BURN_IN_DAYS = 7


def fingerprint(z, start):
    """For every feature the value furthest from 0 in the first minutes of the event."""
    w = z.drop(columns="ts_utc").to_numpy()[start:start + WINDOW]
    w = w[~np.isnan(w).any(axis=1)]
    return w[np.abs(w).argmax(axis=0), np.arange(w.shape[1])] if len(w) else None


def normalised_day(before, day, min_valid_share=None):
    """z-values of one day, scaled with the days before it."""
    bars = pd.concat([before, day], ignore_index=True)
    z = normalise.normalise(trade_features.compute(bars), min_valid_share)
    return z.iloc[len(before):].reset_index(drop=True)


def read_before(store, symbol, date):
    d = dt.date.fromisoformat(date)
    days = [(d - dt.timedelta(days=i)).isoformat() for i in range(BURN_IN_DAYS, 0, -1)]
    return pd.concat([pd.read_parquet(barstore.paths(store, symbol, x)[0]) for x in days], ignore_index=True)


def changed_minutes(original, injected, events):
    """Minutes outside events and their tails whose values are not the original ones (H-SR3)."""
    free = np.ones(len(original), bool)
    for e in events.itertuples():
        free[e.start_minute:e.affected_until] = False
    cols = [c for c in original.columns if c != "ts_utc"]
    a, b = original.loc[free, cols].to_numpy(float), injected.loc[free, cols].to_numpy(float)
    return int((~np.isclose(a, b, rtol=1e-12, atol=0, equal_nan=True)).any(axis=1).sum()), int(free.sum())


def separability(real, other, seed=0, n_boot=2000, groups=None):
    """Out-of-fold AUC of real vs other, for two classifiers, with a bootstrap interval. Rows of one group share a fold."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if min(len(real), len(other)) < 10:
        return {"n_real": len(real), "n_other": len(other), "note": "too few events"}
    x, y = np.vstack([real, other]), np.r_[np.ones(len(real), int), np.zeros(len(other), int)]
    folds, rng, out = (StratifiedKFold if groups is None else StratifiedGroupKFold)(5, shuffle=True, random_state=seed), np.random.default_rng(seed), {"n_real": len(real), "n_other": len(other)}
    models = {"random_forest": RandomForestClassifier(300, random_state=seed, class_weight="balanced"),
              "logistic": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))}
    for name, model in models.items():
        p = cross_val_predict(model, x, y, groups=groups, cv=folds, method="predict_proba")[:, 1]
        boot = []
        for _ in range(n_boot):
            i = rng.integers(0, len(y), len(y))
            if 0 < y[i].sum() < len(i):
                boot.append(roc_auc_score(y[i], p[i]))
        out[name] = {"auc": round(float(roc_auc_score(y, p)), 3), "ci95": [round(float(q), 3) for q in np.quantile(boot, [0.025, 0.975])]}
    return out


def profile_correlation(real, other):
    a, b = (pd.Series(np.median(x, axis=0)).rank() for x in (real, other))
    return round(float(a.corr(b)), 3)


def report(real_calibration, real, synthetic, normal, changed, checked, controls=None):
    """All numbers and verdicts of the protocol. `synthetic` maps version -> fingerprints."""
    out = {"protocol": "S-R1", "reference": {"real_calibration_vs_real": separability(real, real_calibration)}, "versions": {}}
    for v, s in synthetic.items():
        sep = separability(real, s)
        rho = profile_correlation(real, s) if len(s) and len(real) else None
        out["versions"][v] = {"real_vs_synthetic": sep, "profile_rank_correlation": rho,
                              "synthetic_vs_normal": separability(s, normal[v]),
                              "H-SR1": sep["random_forest"]["auc"] <= 0.80 if "random_forest" in sep else None,      # None = not enough events
                              "H-SR2": rho >= 0.6 if rho is not None else None}
    for v, (pairs_real, pairs_control, coins) in (controls or {}).items():
        sep = separability(pairs_real, pairs_control, groups=np.r_[coins, coins])
        out["versions"][v]["same_coin_real_vs_synthetic"] = sep
        out["versions"][v]["H-SR1c"] = sep["random_forest"]["auc"] <= 0.80 if "random_forest" in sep else None
    out["H-SR3"] = {"pass": changed == 0 if checked else None, "minutes_checked": checked, "minutes_changed": changed}
    return out

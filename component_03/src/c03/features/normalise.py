"""Causal robust scaling: (x - median) / scale, both taken from the past 7 days only.

scale = 1.4826 x MAD. When more than half of the window is one repeated value the MAD is 0; then
1.2533 x mean absolute deviation is used (Iglewicz and Hoaglin). A constant window gives 0.
Statistics are refreshed at every full hour (DESIGN CHOICE: exact median/MAD, cheap enough for live use).
"""
import numpy as np
import pandas as pd

from c03.common import config


def past_statistics(window):
    """Median and scale of each column of a [minutes, features] array without NaN."""
    w = np.ascontiguousarray(window.T)
    med = np.median(w, axis=1)
    dev = np.abs(w - med[:, None])
    mean_dev = dev.mean(axis=1)
    mad = 1.4826 * np.median(dev, axis=1)
    return med, np.where(mad > 0, mad, 1.2533 * mean_dev)


def normalise(features, min_valid_share=None, clip=None):
    """Raw features in, z-values out. NaN while too little of the 7 days is available (half, unless given). `clip` is for checks only; every model uses the setting."""
    cfg = config.load("features")["normalisation"]
    size, step = cfg["window_minutes"], cfg["refresh_minutes"]
    clip = cfg["clip"] if clip is None else clip
    need = (cfg["min_valid_share"] if min_valid_share is None else min_valid_share) * size
    names = [c for c in features.columns if c != "ts_utc"]
    x = features[names].to_numpy(dtype=float)
    valid = ~np.isnan(x).any(axis=1)
    minute = pd.DatetimeIndex(features["ts_utc"]).as_unit("s").asi8 // 60
    out = np.full_like(x, np.nan)
    starts = np.flatnonzero(minute % step == 0)
    for s, e in zip(starts, np.r_[starts[1:], len(x)]):
        lo = max(s - size, 0)
        past = x[lo:s][valid[lo:s]]                       # strictly before the hour being scaled
        if len(past) < max(need, 1):
            continue
        med, scale = past_statistics(past)
        diff = x[s:e] - med
        out[s:e] = np.clip(np.divide(diff, scale, out=np.where(np.isnan(diff), np.nan, 0.0), where=scale > 0), -clip, clip)
    out[~valid] = np.nan
    result = pd.DataFrame(out, columns=names, index=features.index)
    result.insert(0, "ts_utc", features["ts_utc"].to_numpy())
    return result

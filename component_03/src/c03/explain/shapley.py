"""Which signals mattered? Exact Shapley values of the feature groups for the fused score (protocol E1, part A).

A group outside a coalition takes the values of normal stretches (interventional value function: Janzing et al. 2020), averaged over all of them.
With three groups all 8 coalitions are computed, so nothing is estimated except the mean over the normal stretches.
"""
from itertools import combinations
from math import factorial

import numpy as np

from c03.common import config
from c03.features.trade_features import feature_groups, feature_names


def columns():
    names = feature_names()
    return {g: np.array([names.index(f) for f in fs]) for g, fs in feature_groups().items()}


def coalitions(groups):
    return [c for k in range(len(groups) + 1) for c in combinations(groups, k)]


def values(score, window, background):
    """{coalition: mean score when only its groups keep the values of `window`}"""
    cols, out, n = columns(), {}, len(background)
    sets = coalitions(tuple(cols))
    x = np.concatenate([background] * len(sets)).copy()
    for i, c in enumerate(sets):
        for g in c:
            x[i * n:(i + 1) * n][:, :, cols[g]] = window[:, cols[g]]
    s = score(x)
    for i, c in enumerate(sets):
        out[c] = float(np.mean(s[i * n:(i + 1) * n]))
    return out


def shapley(v):
    """{group: contribution}; the contributions add up to v(all) - v(none)."""
    groups = max(v, key=len)
    m, out = len(groups), {}
    for g in groups:
        others = [c for c in v if g not in c]
        out[g] = sum(factorial(len(c)) * factorial(m - len(c) - 1) / factorial(m) * (v[tuple(h for h in groups if h in c or h == g)] - v[c]) for c in others)
    return out


def explain(scorer, window, background=None):
    """For one minute: contribution and share of every group, and the share of every detector."""
    n = config.load("evidence")["explain"]["background"]
    background = scorer.background[::2][:n] if background is None else background
    window = window[-scorer.minutes:]
    v = values(scorer.fused, window, background)
    c = shapley(v)
    up = {g: max(x, 0.0) for g, x in c.items()}
    labels, total = config.load("features")["labels"], sum(up.values()) or 1.0
    r = {n: float(x[0]) for n, x in scorer.ranks(window[None]).items()}
    parts = [float(p[0]) for p in scorer.fusion.parts({n: np.array([x]) for n, x in r.items()})]
    leading = scorer.fusion.channels[int(np.argmax(parts))]                                    # the channel that set the score
    whole = sum(r[n] for n in leading) or 1.0
    groups = [{"id": g, "label": labels[g], "contribution": round(x, 4), "share": round(up[g] / total, 4)} for g, x in sorted(c.items(), key=lambda t: -t[1])]
    return {"groups": groups, "usual": round(v[()], 4), "models": [{"id": n, "share": round(r[n] / whole, 4)} for n in sorted(leading, key=lambda n: -r[n])]}

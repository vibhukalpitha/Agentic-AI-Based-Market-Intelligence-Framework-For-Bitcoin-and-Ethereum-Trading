"""What the detectors see of an order book: one row per second, once from the side of the bids and once from the side of the asks.

Every number is relative to the hour before, so both coins and all months can share one model. Nothing looks ahead.
"""
import numpy as np
import pandas as pd

from c03.common import config
from c03.orderbook.rebuild import SIDES

RULES = ("rule_largest", "rule_one_sided", "rule_cancelled", "rule_empty")
LIMIT = 5.0                                 # log ratios are cut here: 1/150 to 150 times the usual value


def names():
    bins, zones = config.load("orderbook")["bins_bp"], config.load("orderbook_detector")["zones_bp"]
    one = [*(f"depth_{b:g}" for b in bins), "largest", "largest_bp", *(f"added_{z:g}" for z in zones), *(f"taken_{z:g}" for z in zones)]
    return [*(f"own_{n}" for n in one), *(f"other_{n}" for n in one), "messages", "best_moves", "spread", "price_move"]


def usual(x):
    """Median of the hour before for every column of x [seconds, columns]; only earlier seconds are used."""
    c = config.load("orderbook_detector")["usual"]
    p = c["minutes"] * 60 // c["every"]
    seen = pd.DataFrame(x[::c["every"]]).rolling(p, min_periods=p // 2).median().shift(1).to_numpy()
    return np.repeat(seen, c["every"], axis=0)[: len(x)]


def _ratio(x, u, floor=0.0):
    """Log of the value over its usual value. The floor keeps a little volume in a nearly empty group from looking like a lot."""
    return np.clip(np.log((x + floor + 0.01 * u + 1e-9) / (u + floor + 1e-9)), -LIMIT, LIMIT)


def views(table):
    """([2, seconds, features], {rule: [2, seconds]}). NaN where the book or the hour before is missing."""
    cfg, det = config.load("orderbook"), config.load("orderbook_detector")
    bins, zones = np.array(cfg["bins_bp"], float), det["zones_bp"]
    zone_of = np.searchsorted(zones, bins)
    column = lambda n: table[n].to_numpy(np.float64)
    side, rules = [], {}
    raw = {}
    for s in SIDES:
        depth, added, taken = (np.stack([column(f"{k}_{s}_{b:g}") for b in bins], axis=1) for k in ("depth", "added", "taken"))
        zone = lambda x: np.stack([x[:, zone_of == z].sum(axis=1) for z in range(len(zones))], axis=1)
        waits, largest = zone(depth), column(f"largest_{s}")[:, None]
        u = usual(np.concatenate([depth, waits, largest], axis=1))
        u_depth, u_wait, u_largest = np.split(u, [len(bins), len(bins) + len(zones)], axis=1)
        raw[s] = {"added": zone(added), "taken": zone(taken), "u": u_wait, "near": _ratio(waits[:, 0], u_wait[:, 0])}
        floor = (det["repair"] or {"floor_share": 0.0})["floor_share"] * u_wait[:, :1]                       # share of the usual depth near the price
        flow = lambda x: np.log1p(np.minimum(x / (u_wait + 1e-9), 1e3))
        side.append(np.concatenate([_ratio(depth, u_depth, floor), _ratio(largest, u_largest), column(f"largest_{s}_bp")[:, None] / 10, flow(raw[s]["added"]), flow(raw[s]["taken"])], axis=1))
    bid, ask = column("bid"), column("ask")
    middle = np.log(bid + ask)
    move = np.diff(middle, prepend=middle[:1]) * 1e4
    size = np.abs(move)
    typical = pd.Series(size).shift(1).rolling(3600, min_periods=1800).mean().to_numpy() + 1e-3
    counts = np.stack([column("messages"), ask - bid], axis=1)
    shared = np.concatenate([_ratio(counts[:, :1], usual(counts[:, :1])), np.log1p(column("best_moves"))[:, None], _ratio(counts[:, 1:], usual(counts[:, 1:]))], axis=1)
    out = np.stack([np.concatenate([side[s], side[1 - s], shared, np.clip(sign * move / typical, -50, 50)[:, None]], axis=1) for s, sign in ((0, 1), (1, -1))])

    at = names().index("own_largest")
    came = lambda s: pd.Series(raw[s]["added"][:, :2].sum(axis=1)).rolling(60, min_periods=1).max().to_numpy()
    rules["rule_largest"] = out[:, :, at]
    rules["rule_one_sided"] = np.stack([raw[a]["near"] - raw[b]["near"] for a, b in (SIDES, SIDES[::-1])])
    rules["rule_cancelled"] = np.stack([np.minimum(raw[s]["taken"][:, :2].sum(axis=1), came(s)) / (raw[s]["u"][:, 0] + 1e-9) for s in SIDES])
    rules["rule_empty"] = np.stack([-raw[s]["near"] for s in SIDES])
    missing = np.isnan(out).any(axis=(0, 2))
    out[:, missing] = np.nan
    for r in rules.values():
        r[:, missing] = np.nan
    return out.astype(np.float32), rules

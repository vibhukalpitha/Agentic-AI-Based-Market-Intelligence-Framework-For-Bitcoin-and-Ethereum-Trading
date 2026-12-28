"""`orderbook diagnose`: why were tiny planted events found? (protocol L2, section 6)

Runs with the models from before the repair, on TUNE. Two questions: does a find depend on how full the distance group usually is that
the order was put into, and which changed numbers cause it?
"""
import logging
import time

import numpy as np
import pandas as pd

from c03.common import config
from c03.models import evaluate
from c03.models.base import read_json, write_json
from c03.orderbook import build, check, detector, features, result
from c03.orderbook.rebuild import SIDES

log = logging.getLogger("c03.orderbook")
PARTS = {"depth": ("depth_",), "flow": ("added_", "taken_"), "largest": ("largest_",), "messages": ("messages",)}
SHARES = (0, 0.1, 0.5, 2, np.inf)
NOTHING = 1e-9


def only(table, changed, part):
    """The untouched day with one kind of planted number."""
    out = table.copy()
    for c in table.columns:
        if c.startswith(PARTS[part]):
            out[c] = changed[c]
    return out


def share_of_group(table, changed, events):
    """Per event: the planted volume over the usual volume of the distance group it was put into; the largest of all groups."""
    bins, out = config.load("orderbook")["bins_bp"], np.zeros(len(events))
    for s in SIDES:
        columns = [f"depth_{s}_{b:g}" for b in bins]
        real, u = table[columns].to_numpy(float), features.usual(table[columns].to_numpy(float))
        added = changed[columns].to_numpy(float) - real
        for k, e in enumerate(events.itertuples()):
            if e.side == s:
                out[k] = np.nanmax(np.abs(added[e.start_minute:e.end_minute]).max(axis=0) / (u[e.start_minute] + 1e-9))
    return out


def cmd_diagnose(a):
    if detector.cfg()["repair"]:
        raise ValueError("this looks at the detector before the repair: set C03_CFG__ORDERBOOK_DETECTOR__REPAIR=null")
    frozen = read_json(result.folder(), "frozen.json")
    if frozen["settings"] != result.settings() or "check" not in frozen:
        raise ValueError("needs the detector of the failed check")
    file = result.folder() / "diagnosis.json"
    if not file.exists():
        days, models, rows, t0 = result.Days("TUNE"), detector.Models(), [], time.time()
        limit, grace = days.limit(result.single("known")), detector.cfg()["evaluation"]["grace_seconds"]
        for k, (symbol, date) in enumerate(days.keys, 1):
            table = pd.read_parquet(build.file_of(symbol, date))
            tables = {size: check.plant_small(table, symbol, date, size) for size in (NOTHING, 0.02, 0.2)}
            cases = {("all", size): t for size, (t, _) in tables.items()} | {(p, 0.02): only(table, tables[0.02][0], p) for p in PARTS}
            for (part, size), t in cases.items():
                events = tables[size][1]
                found, _ = evaluate.detected(events, {(symbol, date): check.known_score(models, t)}, limit, grace)
                rows.append(pd.DataFrame({"part": part, "size": size, "symbol": symbol, "pattern": events["pattern"], "share": share_of_group(table, tables[size][0], events), "found": found}))
            log.info("diagnosed %d of %d days, about %.0f minutes left", k, len(days.keys), (time.time() - t0) / k * (len(days.keys) - k) / 60)
        write_json(result.folder(), file.name, summary(pd.concat(rows, ignore_index=True)))
    print(markdown(read_json(result.folder(), file.name)))
    return 0


def summary(t):
    rate = lambda g: {str(k): [round(float(x.mean()), 3), len(x)] for k, x in g["found"] if len(x)}
    whole = t[t["part"] == "all"]
    orders = whole[(whole["pattern"] != "O3_pull") & (whole["size"] > NOTHING)]
    group = pd.cut(orders["share"], SHARES, right=False)
    return {"by_part": {p: rate(g.groupby("pattern")) for p, g in t[t["size"] == 0.02].groupby("part")},
            "by_size": {("nothing" if s == NOTHING else str(s)): rate(g.groupby("pattern")) for s, g in whole.groupby("size")},
            "by_share_of_group": {str(s): rate(g.groupby(group[g.index], observed=True)) for s, g in orders.groupby("size")},
            "by_symbol": {str(s): rate(g.groupby("symbol")) for s, g in orders.groupby("size")}}


def markdown(r):
    lines = ["# L2: why were tiny planted events found? (TUNE, detector before the repair)", "Each entry: share found (events)."]
    show = lambda d: "; ".join(f"{k}: {v[0]:.3f} ({v[1]})" for k, v in d.items())
    for title, key in (("Size 0.02, only one kind of number changed", "by_part"), ("Size", "by_size"), ("Planted volume over the usual volume of its distance group", "by_share_of_group"), ("Coin", "by_symbol")):
        lines += ["", f"## {title}", *(f"- {k}: {show(v)}" for k, v in r[key].items())]
    return "\n".join(lines)

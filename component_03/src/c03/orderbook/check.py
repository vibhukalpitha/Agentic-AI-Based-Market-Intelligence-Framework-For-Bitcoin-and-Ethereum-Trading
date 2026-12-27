"""Checks before TEST (protocol L2, section 5): are the simple rules treated fairly, does the detector see the pattern or only the planting, and does the output that never saw a pattern belong into the score?"""
import copy
import logging
import time

import numpy as np
import pandas as pd

from c03.common import config
from c03.models import evaluate
from c03.models.base import read_json, write_json
from c03.orderbook import build, detector, features, result
from c03.orderbook.plant import DAY, PATTERNS, Day, one, starts
from c03.scoring.fusion import Fusion, TailRank

log = logging.getLogger("c03.orderbook")
BUDGETS = (2, 10, 50, 200)
SIZES = (0.02, 0.2, 0.5)                    # of the usual depth, or the share that is pulled
NEW, MARGIN = "SEQ_U", 0.02                 # the known-pattern output, and the unknown-pattern output as its own channel


def plant_small(table, symbol, date, size):
    """The events of the day at the same places, but all of one small size."""
    day, cfg = Day(table), copy.deepcopy(config.load("orderbook"))
    cfg["plant"]["spoof"]["size"] = cfg["plant"]["layer"]["size"] = [size, size]
    cfg["plant"]["pull"]["share"] = [size, size]
    day.cfg = cfg
    rng = np.random.default_rng([cfg["seed"], int(date.replace("-", "")), config.load("data")["symbols"].index(symbol), 71])
    rows, order = [], [PATTERNS[k % len(PATTERNS)] for k in range(cfg["plant"]["per_day"])]
    for k, first in enumerate(sorted(starts(rng, day, len(order), cfg["plant"]["apart_minutes"] * 60))):
        rows.append({"symbol": symbol, "date": date, "pattern": order[k], "start_minute": first, **one(rng, day, order[k], first)})
    return day.result(), pd.DataFrame(rows).rename(columns={"end": "end_minute"})


def known_score(models, table):
    x, _ = features.views(table)
    out = np.max([np.mean([detector.sequence_scores(m, detector.standard(v, models.mean, models.std))[:, 0] for m in models.nets], axis=0) for v in x], axis=0)
    return np.where(detector.scored(x), out, np.nan)


def rules_check(days, frozen):
    """Recall at larger budgets, and how many untouched seconds share the largest value a rule can give."""
    out, chosen = {}, result.ranked(frozen, frozen["chosen"])
    for n in (*features.RULES, "scan", "xgboost", "chosen"):
        value = chosen if n == "chosen" else result.single(n)
        s, _ = days.normal(value)
        out[n] = {"recall": {str(b): round(float(days.recall(value, b)[0].mean()), 3) for b in BUDGETS}, "seconds_at_its_largest_value": int((s >= s.max() - 1e-6).sum())}
    return out


def placebo_check(days, frozen):
    """Recall by size with the limit of the untouched days. The untouched seconds at the same places show what chance finds."""
    limit = days.limit(result.single("known"))
    grace, models, rows, t0 = detector.cfg()["evaluation"]["grace_seconds"], detector.Models(), [], time.time()
    for k, (symbol, date) in enumerate(days.keys, 1):
        table, clean = pd.read_parquet(build.file_of(symbol, date)), {(symbol, date): days.clean[k - 1]["known"]}
        for size in SIZES:
            changed, events = plant_small(table, symbol, date, size)
            found, _ = evaluate.detected(events, {(symbol, date): known_score(models, changed)}, limit, grace)
            chance, _ = evaluate.detected(events, clean, limit, grace)
            rows.append(pd.DataFrame({"size": size, "pattern": events["pattern"], "found": found, "chance": chance}))
        log.info("checked %d of %d days, about %.0f minutes left", k, len(days.keys), (time.time() - t0) / k * (len(days.keys) - k) / 60)
    t = pd.concat(rows)
    out = {str(s): {"recall": round(float(g["found"].mean()), 3), "chance": round(float(g["chance"].mean()), 3), "by_pattern": {p: round(float(x), 3) for p, x in g.groupby("pattern")["found"].mean().items()}} for s, g in t.groupby("size")}
    least = out[str(SIZES[0])]
    return {"sizes": out, "pass": least["recall"] <= least["chance"] + 0.05}


def second_channel(days, frozen):
    """Add the candidate SEQ_U to the frozen file; it is chosen if its mean is at least MARGIN above the present choice."""
    rank, channels, pattern = {n: TailRank(**r) for n, r in frozen["rank"].items()}, [["known"], ["unknown"]], days.events["pattern"].to_numpy()
    for p in (None, *PATTERNS):
        key = lambda n: f"{n}|{p}" if p else n
        frozen["fusions"][p or "all"][NEW] = Fusion.fit(channels, {n: rank[key(n)](days.normal(result.single(key(n)))[0]) for n in ("known", "unknown")}).to_dict()
    mean = lambda f: float(np.mean([f[pattern == p].mean() for p in PATTERNS]))
    new = result.unseen(days, frozen, NEW)
    seen, unseen = mean(days.recall(result.ranked(frozen, NEW))[0]), mean(new)
    frozen["candidates"][NEW] = {"seen": round(seen, 4), "unseen": round(unseen, 4), "mean": round((seen + unseen) / 2, 4)}
    return {**frozen["candidates"][NEW], "unseen_by_pattern": {p: round(float(new[pattern == p].mean()), 3) for p in PATTERNS},
            "unknown_alone_by_pattern": {p: round(float(x), 3) for p, x in pd.Series(days.recall(result.single("unknown"))[0]).groupby(pattern).mean().items()}}


def cmd_check(a):
    if (result.folder() / "result_test.json").exists():
        raise ValueError("TEST was already opened: these checks belong before it")
    frozen = read_json(result.folder(), "frozen.json")
    if frozen["settings"] != result.settings():
        raise ValueError("the frozen detector belongs to other settings")
    if "check" not in frozen:
        days, before = result.Days("TUNE"), frozen["chosen"]
        c = {"before": before, "against_xgboost": result.compare(days.recall(result.ranked(frozen, before))[0], days.recall(result.single("xgboost"))[0], days.events["date"]), "rules": rules_check(days, frozen)}
        c["second_channel"] = second_channel(days, frozen)
        c["placebo"] = placebo_check(days, frozen)
        if c["second_channel"]["mean"] >= frozen["candidates"][before]["mean"] + MARGIN:
            frozen["chosen"] = NEW
            frozen["limit"] = days.limit(result.ranked(frozen, NEW))
            frozen["tune"] = result.tables(days, frozen)
            frozen["strongest_untouched"] = result.strongest(days, result.ranked(frozen, NEW))
        frozen["check"] = c
        write_json(result.folder(), "frozen.json", frozen)
    print(markdown(frozen))
    return 0


def markdown(frozen):
    c = frozen["check"]
    x, s = c["against_xgboost"], c["second_channel"]
    lines = ["# L2 checks before TEST (TUNE only)", "", "| Detector | " + " | ".join(f"{b} false/day" for b in BUDGETS) + " | seconds at its largest value |", "|---" * (len(BUDGETS) + 2) + "|"]
    lines += [f"| {n} | " + " | ".join(f"{v:.3f}" for v in r["recall"].values()) + f" | {r['seconds_at_its_largest_value']} |" for n, r in c["rules"].items()]
    lines += ["", f"{c['before']} against XGBoost: {x['difference']:+.3f}, {x['ci95'][0]:+.3f} to {x['ci95'][1]:+.3f}", "", "| Planted size | Found | By chance | " + " | ".join(PATTERNS) + " |", "|---" * (3 + len(PATTERNS)) + "|"]
    lines += [f"| {k} | {r['recall']:.3f} | {r['chance']:.3f} | " + " | ".join(f"{r['by_pattern'][p]:.3f}" for p in PATTERNS) + " |" for k, r in c["placebo"]["sizes"].items()]
    lines += ["", f"Placebo (almost nothing planted): {'passed' if c['placebo']['pass'] else 'FAILED, TEST must stay closed'}", "",
              f"{NEW}: shown {s['seen']:.3f}, left out {s['unseen']:.3f}, mean {s['mean']:.3f} (before: {frozen['candidates'][c['before']]['mean']:.3f}). Left out: {s['unseen_by_pattern']}. Unknown output alone: {s['unknown_alone_by_pattern']}",
              f"Frozen now: {frozen['chosen']}. TEST: still closed."]
    return "\n".join(lines)

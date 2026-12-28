"""`score placebo`: does the score see the pattern, or only that something was planted? (protocol T1, section 5)

The DEV events are planted again, but with only a small part of what a usual minute has. At the smallest strength almost nothing is
there, so the score must not find more than it finds by chance at the same places of the untouched days. TEST opens only after this.
"""
import logging

import numpy as np
import pandas as pd

from c03.common import config, paths
from c03.models import evaluate, refresh
from c03.models.base import read_json, write_json
from c03.scoring import integrity, opened, refreshed, run
from c03.scoring.fusion import Fusion
from c03.synth import plan

log = logging.getLogger("c03.scoring")


def stamp():
    return {"settings": run.settings(), "refresh": refresh.settings(), "adopted": bool(integrity.active().get("adopted")), "placebo": plan.settings_hash("placebo")}


def require_pass():
    f = run.folder() / "placebo.json"
    if not f.exists() or {k: v for k, v in read_json(run.folder(), "placebo.json").items() if k in stamp()} != stamp():
        raise ValueError("run `score placebo` first: TEST stays closed")
    if not read_json(run.folder(), "placebo.json")["pass"]:
        raise ValueError("the placebo check failed: TEST stays closed")


def untouched():
    """{symbol: the stored fused score of every real DEV minute}"""
    s, out = config.load("splits")["splits"], {}
    for symbol in config.load("data")["symbols"]:
        t = pd.read_parquet(paths.data_dir() / "scores" / f"{symbol}_{s['DEV']['start']}_{s['CAL']['end']}.parquet", columns=["ts_utc", "fused"])
        date = t["ts_utc"].dt.strftime("%Y-%m-%d")
        out[symbol] = t.assign(date=date)[date <= s["DEV"]["end"]].reset_index(drop=True)
    return out


def limit_of(real):
    """The threshold with 2 false episodes per symbol-day on the untouched minutes."""
    ev = config.load("models")["evaluation"]
    s = np.concatenate([t["fused"].to_numpy(float) for t in real.values()])
    at = np.concatenate([np.arange(len(t)) + k * 10_000_000 for k, t in enumerate(real.values())])
    ok = ~np.isnan(s)
    return evaluate.threshold(s[ok], at[ok], len(s) / 1440, ev["primary_budget"], ev["episode_gap_minutes"])


def score_days(det, pieces):
    """{key: fused score of the last 1440 minutes}; key = (set, symbol, date). Every day by the models of its month."""
    active = integrity.active()
    if not active.get("adopted"):
        static = opened.Static(det, read_json(run.folder(), "frozen.json"))
        models = {n: det.models[n] for n in static.fusion.inputs}
        return {k: static.fused(opened.mean_scores(models, z, det.W))[-1440:] for k, z in pieces.items()}
    channels, s = active["candidates"][active["chosen"]]["channels"], config.load("splits")["splits"]
    months, dev, out = refresh.months(s["DEV"]["start"], s["DEV"]["end"]), run.Dev(det, score=False), {}
    of = {k: str(refresh.month_of([k[-1]], months)[0]) for k in pieces}
    for name in sorted(set(of.values())):
        month = refreshed.Month(name, dev, det.store, [n for c in channels for n in c])
        fusion = Fusion.fit(channels, month.usual)
        for k in (k for k in pieces if of[k] == name):
            out[k] = fusion({n: month.rank[n](v) for n, v in opened.mean_scores(month.models, pieces[k], month.W).items()})[-1440:]
        log.info("%s is scored", name)
    return out


def cmd_placebo(a):
    if read_json(run.folder(), "frozen.json")["settings"] != run.settings():
        raise ValueError("the frozen score belongs to other settings")
    f = run.folder() / "placebo.json"
    if not f.exists() or any(read_json(run.folder(), f.name).get(k) != v for k, v in stamp().items()):
        if run.is_opened():
            raise ValueError("TEST was already opened: this check belongs before it")
        real, cfg = untouched(), config.load("placebo")
        limit, grace, det = limit_of(real), config.load("models")["evaluation"]["grace_minutes"], run.Detectors()
        planted = {v: opened.planted_days(v) for v in opened.PLACEBO}
        scored = score_days(det, {(v, *k): z for v, (days, _) in planted.items() for k, z in days.items()})
        out = {}
        for v, (days, events) in planted.items():
            chance = {(s, d): real[s].loc[real[s]["date"] == d, "fused"].to_numpy(float) for s, d in days}
            found, by_chance = (evaluate.detected(events, m, limit, grace)[0] for m in ({k: scored[(v, *k)] for k in days}, chance))
            family = events["family"].to_numpy()
            out[v] = {"strength": cfg["strength"][v], "events": len(events), "recall": round(float(found.mean()), 3), "chance": round(float(by_chance.mean()), 3),
                      "by_family": {x: [round(float(found[family == x].mean()), 3), round(float(by_chance[family == x].mean()), 3)] for x in sorted(set(family))}}
        least = min(out.values(), key=lambda r: r["strength"])
        write_json(run.folder(), f.name, {**stamp(), "sets": out, "pass": bool(least["recall"] <= least["chance"] + cfg["max_above_chance"])})
        det.store.clear()
    r = read_json(run.folder(), f.name)
    print(markdown(r))
    return 0 if r["pass"] else 2


def markdown(r):
    families = list(next(iter(r["sets"].values()))["by_family"])
    lines = ["# Placebo check of the Integrity Score (protocol T1, section 5; DEV)", "", "Found / by chance at the same places, 2 false episodes per symbol-day.", "",
             "| Strength | All | " + " | ".join(families) + " |", "|---" * (len(families) + 2) + "|"]
    lines += [f"| {s['strength']} | {s['recall']:.3f} / {s['chance']:.3f} | " + " | ".join(f"{a:.2f} / {b:.2f}" for a, b in s["by_family"].values()) + " |" for s in r["sets"].values()]
    return "\n".join([*lines, "", f"Placebo: {'passed' if r['pass'] else '**FAILED**, TEST stays closed'}"]) + "\n"

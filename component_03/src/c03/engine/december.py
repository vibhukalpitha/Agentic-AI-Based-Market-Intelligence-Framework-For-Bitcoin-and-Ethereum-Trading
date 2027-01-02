"""December 2026, opened once (protocol N2, section 4): python -m c03 version2 december | december-ready.

Two patterns that nobody was shown, and the six known ones, are planted into days that no result of this project has used. All scores come from
the version that was trained up to 30 November. A stopped run goes on.
"""
import datetime as dt
import logging
import os
import time

import numpy as np
import pandas as pd

from c03.common import config, paths
from c03.common.hashing import sha256_config
from c03.common.versions import libraries
from c03.data import barstore
from c03.engine import registry, version2
from c03.features import build as features
from c03.features.trade_features import feature_names
from c03.models.base import read_json, write_json
from c03.pattern import gate, study
from c03.pattern import namer as naming
from c03.scoring import integrity, monthly, run
from c03.synth import plan

log = logging.getLogger("c03.engine")
LOOK_BACK = 200


def folder():
    return version2.folder() / "december"


def cfg():
    return config.load("december")


def month():
    """(first day of the month, last day)."""
    return config.load("splits")["splits"]["LIVE_T"]["start"], str(cfg()["last"])


def days_between(first, last):
    return pd.date_range(first, last).strftime("%Y-%m-%d").tolist()


def store():
    return str(paths.data_dir() / "barstore_v2")


def ready():
    """Everything that is needed, without scoring anything."""
    choice, scorer = config.load("version2_choice"), registry.current()
    if choice["status"] != "frozen":
        raise ValueError("the author has not chosen the names of version 2 yet: December stays closed")
    if study.frozen() is None:
        raise ValueError("the names of version 1 are missing: run `python -m c03 pattern dev` first")
    if scorer.about["trained_until"] >= month()[0]:
        raise ValueError(f"model version {scorer.about['version']} was trained with days of December: take the version of {month()[0]}")
    missing = [f"{s} {d}" for s in config.load("data")["symbols"] for d in days_between(*month()) if not os.path.exists(barstore.paths(store(), s, d)[0])]
    if missing:
        raise FileNotFoundError(f"{len(missing)} days of December are not in the Bar Store, for example {missing[0]}: run `barstore run`")
    rows, stamp = plan.build_december(), plan.settings_hash("december")
    files = {v: [paths.injected_dir("december") / v / "events" / f"{s}_{d}.parquet" for s, d in rows[["symbol", "date"]].drop_duplicates().itertuples(index=False)] for v in cfg()["versions"]}
    old = [f.name for fs in files.values() for f in fs if not features.is_current(f, synth_config=stamp)]
    if old:
        raise FileNotFoundError(f"{len(old)} planted days are missing or old, for example {old[0]}: run `synth days --december`")
    return scorer, files, {"settings": version2.settings(), "december": stamp[:12], "choice": sha256_config(choice["names"])[:12], "model_version": scorer.about["version"], "names_from": study.settings()}


def start(content):
    f = folder() / "started.json"
    if f.exists():
        before = read_json(folder(), f.name)
        if {k: before[k] for k in content} != content:
            raise ValueError("December was opened with other settings: nothing can be changed any more")
        return before
    write_json(folder(), f.name, now := {**content, "opened": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")})
    return now


# ------------------------------------------------------------------ scores
def kept(name, make):
    """{column: values} of one stretch, computed once."""
    f = folder() / "scores" / f"{name}.npz"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f.with_suffix(".part"), "wb") as o:
            np.savez(o, **{k: np.asarray(v, np.float64) for k, v in make().items()})
        f.with_suffix(".part").replace(f)
    with np.load(f) as x:
        return {n: x[n] for n in x.files}


def score(z, scorer, rules, minutes):
    """Every row of z after the look back: the fused score, its detectors and the simple rules."""
    t = scorer.table(z, first=LOOK_BACK)
    return {**t, **{n: np.mean([run.score_minutes(m, z, minutes)[LOOK_BACK:] for m in seeds], axis=0) for n, seeds in rules.items()}}


def real_days(scorer, rules, minutes):
    """{coin: every minute of December with score, p-value and ALERT level}; the week before is scored by the same models, as live. Also the features."""
    first, last = month()
    week, out, feats = config.load("scoring")["reference_days"], {}, {}
    lv = integrity.active()["levels"]
    begin = pd.Timestamp(first) - pd.Timedelta(days=week)
    for s in config.load("data")["symbols"]:
        z = features.scaled(features.read_days(store(), s, days_between(begin - pd.Timedelta(days=features.CONTEXT_DAYS + 1), last)))
        at = int(np.searchsorted(z["ts_utc"], begin.tz_localize("UTC")))
        x = z[feature_names()].to_numpy(np.float32)[at - LOOK_BACK:]
        feats[s] = z.iloc[at - LOOK_BACK:].reset_index(drop=True)
        t = pd.DataFrame({"ts_utc": z["ts_utc"].iloc[at:].to_numpy(), **kept(f"real_{s}", lambda x=x: score(x, scorer, rules, minutes))})
        t["ts_utc"] = pd.DatetimeIndex(t["ts_utc"]).tz_localize("UTC") if pd.DatetimeIndex(t["ts_utc"]).tz is None else t["ts_utc"]
        t["p"] = integrity.p_values(t["fused"])
        t["alert"] = integrity.level_path(t["p"].to_numpy(), lv["alert"], lv["adaptive"])
        out[s] = t
        log.info("untouched minutes of %s are scored", s)
    return out, feats


class Days:
    """The planted days of one version, in the form that the names and the evidence use."""

    def __init__(self, version, files, feats, scorer, rules, minutes):
        self.names, self.days, events, t0, out = feature_names(), {}, [], time.time(), folder() / "features"
        for i, f in enumerate(files, 1):
            symbol, date = f.stem.split("_")
            place = out / "injected" / version / f.name
            if not features.is_current(place, features=features.settings_hash(), synth_config=plan.settings_hash("december")):
                features.build_injected_day(store(), paths.injected_dir("december"), out, plan.settings_hash("december"), version, symbol, date)
            real, day = feats[symbol], pd.Timestamp(date, tz="UTC")
            at = int(np.searchsorted(real["ts_utc"], day))
            z = np.concatenate([real[self.names].to_numpy(np.float32)[at - LOOK_BACK:at], pd.read_parquet(place)[self.names].to_numpy(np.float32)])
            self.days[symbol, date] = {"z": z, "week": None, "score": kept(f"{version}_{symbol}_{date}", lambda z=z: score(z, scorer, rules, minutes))}
            events.append(pd.read_parquet(f))
            if i % 10 == 0 or i == len(files):
                log.info("version %s: %d of %d planted days, about %.0f minutes left", version, i, len(files), (time.time() - t0) / i * (len(files) - i) / 60)
        self.events = pd.concat(events, ignore_index=True)

    def only(self, families):
        out = object.__new__(Days)
        out.names, out.events = self.names, self.events[self.events["family"].isin(families)].reset_index(drop=True)
        keys = set(out.events[["symbol", "date"]].itertuples(index=False, name=None))
        out.days = {k: d for k, d in self.days.items() if k in keys}
        return out


# ------------------------------------------------------------------ the numbers
def namers():
    """(trees, distance) of version 2, fitted on TRAIN with the chosen settings and kept for a later release."""
    c, place = config.load("version2_choice")["names"], version2.folder() / "names"
    mark = {"settings": study.settings(), "choice": sha256_config(c)[:12], "version2": version2.settings()}
    if not (place / "distance.npz").exists() or {k: read_json(place, "manifest.json").get(k) for k in mark} != mark:
        w, t = study.training_table()
        x = naming.describe(w, t["minute"].to_numpy())
        gate.fit_trees(x, t, c["mixed"]).save(place, {**mark, "alpha": c["alpha"], "strange": c["strange"]})
        gate.Distance.fit(x, t).save(place / "distance.npz")
    return naming.Namer.load(place), gate.Distance.load(place / "distance.npz")


def names_of(days, real, trees, distance):
    """Version 1 and version 2 on the same alerts."""
    c, one = config.load("version2_choice")["names"], study.frozen()
    w, t = study.alerts_on_events(days, real)
    if not len(t):
        return None
    x, truth = naming.describe(w, t["minute"].to_numpy()), t["family"].to_numpy(object)
    first = naming.Namer.load(study.folder() / one["settings"]).name(x, one["alpha"])
    second = gate.names(trees.table(x)[1], x, distance, c["alpha"], c["strange"])
    return {n: {**study.judge(v, truth), "by_pattern": study.by_family(v, truth), "given": {naming.label(k): int(sum(y == k for y in v)) for k in sorted({y for y in v if y})}} for n, v in (("version 1", first), ("version 2", second))}


def found(days, tables):
    """Recall of the score and of every simple rule at the usual false alerts on the untouched minutes of December."""
    first = pd.Timestamp(month()[0], tz="UTC")
    clean = {s: t[t["ts_utc"] >= first].reset_index(drop=True) for s, t in tables.items()}
    n_days = sum(len(t) for t in clean.values()) / 1440
    at = np.concatenate([np.arange(len(t)) + k * 10_000_000 for k, t in enumerate(clean.values())])
    hits = {n: run.recall(np.concatenate([t[n].to_numpy() for t in clean.values()]), at, n_days, {k: d["score"][n] for k, d in days.days.items()}, days.events)[0] for n in ("fused", *run.RULES)}
    best = max(run.RULES, key=lambda n: hits[n].mean())
    d, ci = run.compare(hits["fused"], hits[best], days.events["date"])
    family = days.events["family"].to_numpy()
    return {"events": len(days.events), "recall": {n: round(float(h.mean()), 3) for n, h in hits.items()}, "best_rule": best, "difference": d, "ci95": ci, "pass": bool(ci[0] > 0),
            "by_pattern": {f: {n: round(float(hits[n][family == f].mean()), 3) for n in ("fused", best)} for f in sorted(set(family))}}


def months(t):
    """The released ALERT level on the untouched minutes of one coin: share of the planned alerts and episodes per day."""
    (first, last), lv = (d[:7] for d in month()), integrity.active()["levels"]
    b = version2.burden({"": t}, lv["alert"], lv["adaptive"], first, last)
    use = t[t["month"] >= first]
    ratio = monthly.month_table(use, (use["p"] <= use["alert"]).to_numpy(), use["p"].notna().to_numpy(), lv["alert"])["all"]
    return {"share_over_plan": [round(float(x), 2) for x in ratio], "episodes_per_day": b["episodes_per_day"]}


def measure():
    if (folder() / "result.json").exists():
        return read_json(folder(), "result.json")
    scorer, files, stamp = ready()
    trees, distance = namers()
    det = run.Detectors()
    rules, minutes = {n: det.models[n] for n in run.RULES}, det.W
    begun = start(stamp)
    real, feats = real_days(scorer, rules, minutes)
    planted = {v: Days(v, files[v], feats, scorer, rules, minutes) for v in cfg()["versions"]}
    new, known = list(cfg()["families"]), list(config.load("synth")["families"])
    r = {**begun, "libraries": libraries(), "choice_of_names": config.load("version2_choice")["names"], "coin_days": {v: len(d.days) for v, d in planted.items()}}
    for v, d in planted.items():
        r[v] = {"new": {"found": found(d.only(new), real), "names": names_of(d.only(new), real, trees, distance)}, "known": {"found": found(d.only(known), real), "names": names_of(d.only(known), real, trees, distance)}}
    share = lambda x, k: None if x is None else x["version 2"][k]
    named, right = share(r["A"]["new"]["names"], "named"), share(r["A"]["known"]["names"], "right_of_named")
    r["H-N5"] = {"no_name": None if named is None else round(1 - named, 3), "pass": named is not None and 1 - named >= 0.5}
    r["H-N6"] = {"right_of_named": right, "pass": right is not None and right >= config.load("version2")["names"]["min_right"]}
    r["names_released"] = r["H-N5"]["pass"] and r["H-N6"]["pass"]                              # the rule of section 4
    r["H-S11"] = {k: r["A"]["new"]["found"][k] for k in ("difference", "ci95", "best_rule", "pass")}
    r["released_level"] = {s: months(t.assign(month=t["ts_utc"].dt.strftime("%Y-%m"))) for s, t in real.items()}
    write_json(folder(), "result.json", r)
    return r


def markdown(r):
    word = lambda h: "passed" if h["pass"] else "**FAILED**"
    pct = lambda x: "-" if x is None else f"{x:.0%}"
    h, c = r["H-S11"], r["choice_of_names"]
    lines = [f"# December 2026 (protocol N2, section 4), opened {r['opened']}, model version {r['model_version']}", "", f"Names of version 2: {'with' if c['mixed'] else 'without'} mixtures, alpha {c['alpha']}, strange {c['strange']}.", "",
             f"- H-N5 {word(r['H-N5'])}: {pct(r['H-N5']['no_name'])} of the alerts on the two new patterns get no name (needed 50%)", f"- H-N6 {word(r['H-N6'])}: {pct(r['H-N6']['right_of_named'])} of the shown names of known patterns are right (needed 80%)",
             f"- H-S11 {word(h)}: the score minus the best simple rule ({h['best_rule']}) on the new patterns {h['difference']:+.3f} [{h['ci95'][0]:+.3f}, {h['ci95'][1]:+.3f}]",
             f"- Names: {'version 2 goes into the system' if r['names_released'] else 'version 1 stays'}", "",
             "| Version, patterns | Events | Integrity Score | " + " | ".join(run.RULES) + " |", "|---" * (3 + len(run.RULES)) + "|"]
    lines += [f"| {v}, {k} | {f['events']} | {f['recall']['fused']:.3f} | " + " | ".join(f"{f['recall'][n]:.3f}" for n in run.RULES) + " |" for v in ("A", "B") for k in ("new", "known") for f in [r[v][k]["found"]]]
    lines += ["", "Per pattern, Integrity Score and best simple rule: " + "; ".join(f"{v} {p} {x['fused']:.3f} and {x[r[v]['new']['found']['best_rule']]:.3f}" for v in ("A", "B") for p, x in r[v]["new"]["found"]["by_pattern"].items()),
              "", "| Version, patterns | Names of | Alerts | Get a name | Right of the named | Named and right |", "|---|---|---|---|---|---|"]
    for v in ("A", "B"):
        for k in ("new", "known"):
            for n, j in (r[v][k]["names"] or {}).items():
                lines.append(f"| {v}, {k} | {n} | {j['alerts']} | {pct(j['named'])} | {pct(j['right_of_named']) if k == 'known' else 'no name is right'} | {pct(j['named_and_right']) if k == 'known' else '-'} |")
    for k in ("new", "known"):
        for n, j in (r["A"][k]["names"] or {}).items():
            lines.append(f"\nVersion A, {k} patterns, {n}: " + ", ".join(f"{f} {x['alerts']} alerts, {pct(x['named'])} named" + (f", {pct(x['right_of_named'])} right" if k == "known" else "") for f, x in j["by_pattern"].items()) + f". Names given: {j['given']}")
    lines += ["", "The released ALERT level on the untouched days of December (shown, no verdict): " + "; ".join(f"{s}: {', '.join(f'{x:.2f}' for x in b['share_over_plan'])} times the plan, {b['episodes_per_day']:.2f} episodes a day" for s, b in r["released_level"].items())]
    return "\n".join(lines)

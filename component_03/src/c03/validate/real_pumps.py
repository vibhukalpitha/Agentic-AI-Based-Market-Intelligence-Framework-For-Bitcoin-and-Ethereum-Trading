"""Real data (protocol V2 and V3): python -m c03 validate rehearse | level | lists | ready | open | report.

  rehearse the same measurement on the 52 pumps of July to December 2019, which are development data
  level    the open questions of the rehearsal, on the same pumps (level.py)
  lists    are two more lists of pumps good enough? On pumps of late 2019 only (lists.py)
  ready   is everything there? Opens nothing
  open    downloads the pumps from 2020 onward, scores them once and writes the result; a stopped run goes on
  report  the stored result
"""
import argparse
import datetime as dt
import logging
import os
import time

import numpy as np
import pandas as pd

from c03.common import config, paths
from c03.common import logging as c03_logging
from c03.common.hashing import sha256_config
from c03.common.versions import libraries
from c03.engine import registry
from c03.engine.evidence import past_scores
from c03.features.trade_features import feature_names
from c03.impact import run as impact
from c03.models import evaluate, pump_check, train
from c03.models.base import read_json, write_json
from c03.pattern import namer as naming
from c03.pattern import study
from c03.synth import build, pumps
from c03.validate import lists

log = logging.getLogger("c03.validate")
STRETCH = 96
FIRST_DAY = pump_check.CLEAN_DAYS[0] * 1440


def folder():
    return paths.models_dir() / "validation"


def cfg():
    return config.load("validation")["pumps"]


def judged(scorer):
    """What is on trial. After the opening it may not change any more."""
    choice = study.frozen()
    return {"settings": sha256_config(config.load("validation"))[:12], "pump_lists": sha256_config(lists.cfg())[:12], "model_version": scorer.about["version"], "ranks": sha256_config(scorer.about["rank"])[:12],
            "released_names": None if choice is None else f"{choice['settings']} at {choice['alpha']}"}


def synthetic_only():
    """{name: seeds} of the models that never saw a real pump; an error if they are not there."""
    c, out = cfg()["synthetic_only"], {}
    root = paths.models_dir() / f"m1_round{c['round']}"
    r = read_json(root, "result_M1.json")
    for n in c["detectors"]:
        out[f"{n}, planted events only"] = []
        for s in config.load("models")["seeds"]:
            f = train.model_folder(root, r["arm"], "main", n, r["window_minutes"], s)
            if not read_json(f, "manifest.json")["settings"].startswith(c["settings"]):
                raise ValueError(f"{f} is not a model of round {c['round']}")
            out[f"{n}, planted events only"].append(train.detector_class(n).load(f))
    return out, r["window_minutes"]


# ------------------------------------------------------------------ the scores of one pump
def minutes_needed(z, announced, start=None):
    """Minutes with trades on the quiet days and around the announcement; with `start` all from there to the end of that window."""
    need = np.zeros(len(z), bool)
    need[FIRST_DAY if start is None else start:len(z) - 1440] = True
    need[max(announced + pump_check.WINDOW[0], 0) if start is None else start:announced + pump_check.WINDOW[1]] = True
    return np.flatnonzero(need & ~np.isnan(z).any(axis=1))


def score_event(file, scorer, old, old_minutes, start=None):
    """{detector: one score per minute of the file}, NaN where nothing is needed or traded."""
    z, announced = pump_check.read_event(file)
    ends, full = minutes_needed(z, announced, start), np.nan_to_num(z, nan=0.0)
    window = lambda e, n: full[e[:, None] + np.arange(1 - n, 1)]
    parts = [ends[k:k + 4096] for k in range(0, len(ends), 4096)]
    scores = {n: [] for n in ("fused", *scorer.fusion.inputs, *old, "price_only")}
    for e in parts:
        ranks = scorer.ranks(window(e, scorer.minutes))
        scores["fused"].append(scorer.fusion(ranks))
        for n in scorer.fusion.inputs:
            scores[n].append(ranks[n])
        for n, seeds in old.items():
            scores[n].append(np.mean([m.score(window(e, old_minutes)) for m in seeds], axis=0))
        scores["price_only"].append(pump_check.PriceOnly().score(window(e, 1)))
    out = {}
    for n, v in scores.items():
        out[n] = np.full(len(z), np.nan, np.float32)
        if len(ends):
            out[n][ends] = np.concatenate(v)
    return out, announced


def place_of(file, scorer, start=None):
    models = [scorer.about["version"], sha256_config(scorer.about["rank"]), cfg()["synthetic_only"]]
    return folder() / f"pump_scores{'' if start is None else '_long'}_{sha256_config(models)[:12]}" / f"{file.stem}.npz"


def is_kept(file, scorer, start=None):
    return place_of(file, scorer, start).exists()


def kept_scores(file, scorer, old, old_minutes, start=None):
    """(scores, announced minute) of one pump; computed once per model version."""
    kept = place_of(file, scorer, start)
    if not kept.exists():
        kept.parent.mkdir(parents=True, exist_ok=True)
        s, a = score_event(file, scorer, old, old_minutes, start)
        with open(kept.with_suffix(".part"), "wb") as o:
            np.savez(o, announced=a, **s)
        kept.with_suffix(".part").replace(kept)
    with np.load(kept) as x:
        return {n: x[n] for n in x.files if n != "announced"}, int(x["announced"])


def stretch(file, minutes):
    """(stretches, minutes since 1970) that end at the given rows of a pump file; empty minutes count as usual."""
    z, _ = pump_check.read_event(file)
    first = pd.Timestamp(pd.read_parquet(file, columns=["ts_utc"])["ts_utc"].iloc[0])
    at = np.asarray(minutes, int)
    return np.nan_to_num(z, nan=0.0)[at[:, None] + np.arange(1 - STRETCH, 1)], int(first.timestamp() // 60) + at


# ------------------------------------------------------------------ the numbers
def limit_of(scores, budget):
    """Highest burden that is allowed on the quiet days of all given pumps together."""
    gap, days = config.load("models")["evaluation"]["episode_gap_minutes"], pump_check.CLEAN_DAYS
    clean = np.arange(FIRST_DAY, (days[-1] + 1) * 1440)
    s, at = np.concatenate([x[clean] for x in scores]), np.concatenate([clean + i * 100_000 for i in range(len(scores))])
    ok = ~np.isnan(s)
    return evaluate.threshold(s[ok], at[ok], len(scores) * len(days), budget, gap) if ok.any() else np.inf


def found_at(s, announced, limit):
    """Minutes from the announcement to the first alert in the window; NaN if there is none."""
    a, b = pump_check.WINDOW
    hit = np.flatnonzero(s[max(announced + a, 0):announced + b] > limit)
    return float(max(announced + a, 0) + hit[0] - announced) if len(hit) else np.nan


def measure(scores, announced, coins, years, new):
    budget = cfg()["budget_per_day"]
    ev, out, found_by = {**config.load("models")["evaluation"], "primary_budget": budget}, {}, {}
    for n in scores[0]:
        s = [x[n] for x in scores]
        found, chance = pump_check.measure(s, announced, ev)
        limit = limit_of(s, budget)
        delay = np.array([found_at(x, a, limit) for x, a in zip(s, announced)])
        own = np.array([np.isfinite(found_at(x, a, limit_of([x], budget))) for x, a in zip(s, announced)])
        found_by[n] = found
        out[n] = {"recall": round(float(found.mean()), 3), "ci95": evaluate.bootstrap_days(found, coins, ev["bootstrap"]), "chance": round(float(chance.mean()), 3),
                  "above_chance_ci95": evaluate.bootstrap_days(found - chance, coins, ev["bootstrap"]), "new_coins": round(float(found[new].mean()), 3) if new.any() else None, "limit_per_coin": round(float(own.mean()), 3)}
        if n == "fused":
            out[n]["by_year"] = {y: [int((years == y).sum()), round(float(found[years == y].mean()), 3)] for y in sorted(set(years))}
            out[n]["median_minutes_after_the_announcement"] = float(np.nanmedian(delay)) if np.isfinite(delay).any() else None
    return out, found_by


def names_of(files, scores, announced, limit):
    """Names of the found pumps, and of the false alerts of the quiet days before them."""
    choice = study.frozen()
    if choice is None or choice["alpha"] is None:
        return None
    namer, gap = naming.Namer.load(study.folder() / choice["settings"]), config.load("models")["evaluation"]["episode_gap_minutes"]
    given = {"pumps": [], "quiet": []}
    for f, s, a in zip(files, scores, announced):
        at = []
        lo = max(a + pump_check.WINDOW[0], 0)
        w = np.nan_to_num(s[lo:a + pump_check.WINDOW[1]], nan=-np.inf)
        if w.max() > limit:
            at.append(("pumps", lo + int(w.argmax())))
        hit = np.flatnonzero(np.nan_to_num(s[FIRST_DAY:len(s) - 1440], nan=-np.inf) > limit) + FIRST_DAY
        for part in np.split(hit, np.flatnonzero(np.diff(hit) > gap) + 1) if len(hit) else []:
            at.append(("quiet", int(part[np.argmax(s[part])])))
        if at:
            x, minute = stretch(f, [m for _, m in at])
            for (kind, _), n in zip(at, namer.name(naming.describe(x, minute), choice["alpha"])):
                given[kind].append(n)
    count = lambda v: {naming.label(n): int(sum(x is n if n is None else x == n for x in v)) for n in [*naming.classes()[:-1], None]}
    named = [n for n in given["pumps"] if n is not None]
    right = sum(n == "F1_pump_dump" for n in named) / len(named) if named else None
    return {"asked": len(given["pumps"]), "named": len(named), "right_of_named": None if right is None else round(right, 3), "pumps": count(given["pumps"]), "quiet": count(given["quiet"])}


def stress_scope():
    """V3: share of the ALERT minutes of TEST in its most volatile hours, beside a rule on the price move with as many minutes."""
    s, share, out = config.load("splits")["splits"]["TEST"], config.load("validation")["stress"]["share_of_hours"], {}
    for symbol in config.load("data")["symbols"]:
        bars = impact.read_bars(symbol, s["start"], s["end"])
        rv = bars["rv_1s"].groupby(bars["ts_utc"].dt.floor("h")).sum()
        loud = set(rv.index[rv > rv.quantile(1 - share)])
        t = past_scores(symbol).set_index("ts_utc")
        z = pd.read_parquet(paths.data_dir() / "features" / f"{symbol}.parquet", columns=["ts_utc", "ret_1m"], filters=[("ts_utc", ">=", bars["ts_utc"].iloc[0]), ("ts_utc", "<=", bars["ts_utc"].iloc[-1])]).set_index("ts_utc")["ret_1m"].abs()
        t = t.join(z, how="inner").dropna(subset=["p", "ret_1m"])
        stress, alert = t.index.floor("h").isin(loud), (t["p"] <= t["alert"]).to_numpy()
        price = np.zeros(len(t), bool)
        price[np.argsort(-t["ret_1m"].to_numpy(), kind="stable")[: alert.sum()]] = True
        out[symbol] = {"minutes": len(t), "stress_minutes": round(float(stress.mean()), 4), "alert_minutes": int(alert.sum()), **{n: {"in_stress": round(float(stress[m].mean()), 3) if m.any() else None} for n, m in (("score", alert), ("price_only", price))}}
    return out


# ------------------------------------------------------------------ opening
def ready():
    """Everything that is needed, loaded once. Nothing of the hold-out is touched."""
    scorer = registry.current()
    old, minutes = synthetic_only()
    trained = {pump_check.coin(f) for f in train.pump_files("calibration")}
    if study.frozen() is None:
        raise ValueError("the names of patterns are not frozen (`pattern dev`)")
    return scorer, old, minutes, trained


def download(events, note="pumps_not_complete.json"):
    """Bars of every pump with 7 days of history, as for the earlier pumps. Returns the files and the events without complete files."""
    root, raw = paths.injected_dir(), os.path.join(os.environ.get("C03_RAW_DIR") or paths.injected_dir(), "raw_v2")
    (root / "pumps").mkdir(parents=True, exist_ok=True)
    os.makedirs(raw, exist_ok=True)
    note = folder() / note
    lost = read_json(folder(), note.name) if note.exists() else []
    key = lambda e: f"{e.pair} {e.date}"
    todo = [e for e in events.itertuples() if not build._pump_file(root, e).exists() and key(e) not in lost]
    for i, (e, days) in enumerate(build._prefetch(todo, lambda e: build._fetch_pump(raw, e), 4), start=1):
        if days is None:
            lost.append(key(e))
            write_json(folder(), note.name, lost)
        else:
            build.barstore.write_parquet_atomic(pumps.event_bars(days, e.pair), str(build._pump_file(root, e)), {"announced_minute": e.announced_minute})
        if i % 20 == 0 or i == len(todo):
            log.info("downloaded %d of %d pumps", i, len(todo))
    return [f for f in (build._pump_file(root, e) for e in events.itertuples()) if f.exists()], lost


def open_pumps():
    if (folder() / "result_pumps.json").exists():
        return read_json(folder(), "result_pumps.json")
    if config.load("validation")["status"] != "frozen":
        raise ValueError("protocol V2 is still a draft: the pumps from 2020 onward stay closed")
    scorer, old, minutes, trained = ready()
    on_trial, start = judged(scorer), folder() / "pumps_started.json"
    if start.exists():
        begun = read_json(folder(), start.name)
        if {k: begun[k] for k in on_trial} != on_trial:
            raise ValueError("the pumps were opened with other models or settings: nothing may change after the opening")
    else:
        begun = {**on_trial, "opened": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
        write_json(folder(), start.name, begun)
    events, series = lists.hold_out()
    from c03.validate.level import product_level
    files, lost = download(events)
    if not files:
        raise ValueError("no pump with complete files")
    held = lists_of(files, events)
    main, apart = lists.for_the_verdict(held), lambda m: [f for f, x in zip(files, m) if x]
    if not main.any():
        raise ValueError("no pump of the main list has complete files")
    whole = lambda m: {"listed": int((lists.for_the_verdict(events["lists"]) == m).sum()), **judge(apart(main == m), scorer, old, minutes, trained, held[main == m]), "H-V6": product_level(apart(main == m), events, scorer, minutes)}
    r = {**begun, "libraries": libraries(), "left_out_as_series": series, "without_complete_files": lost, **whole(True), "other_lists": None if main.all() else whole(False), "stress": stress_scope()}
    write_json(folder(), "result_pumps.json", r)
    return r


def rehearse():
    """The pumps of late 2019: they helped to choose models, so this finds weaknesses and proves nothing."""
    name = "result_rehearsal.json"
    scorer, old, minutes, trained = ready()
    on_trial = judged(scorer)
    if (folder() / name).exists() and {k: read_json(folder(), name).get(k) for k in on_trial} == on_trial:
        return read_json(folder(), name)
    from c03.validate.level import product_level
    files = train.pump_files("realism")
    r = {**on_trial, "listed": len(files), "without_complete_files": [], **judge(files, scorer, old, minutes, trained), "H-V6": product_level(files, None, scorer, minutes), "stress": stress_scope()}
    write_json(folder(), name, r)
    return r


def lists_of(files, events):
    """Which lists hold the pump of every file."""
    held = {build._pump_file(paths.injected_dir(), e).name: e.lists for e in events.itertuples()}
    return np.array([held[f.name] for f in files])


def judge(files, scorer, old, minutes, trained, held=None):
    """All numbers of protocol V2 for the given pumps. Finished pumps are kept per model version."""
    parts, announced, t0, new_parts = [], [], time.time(), 0
    for i, f in enumerate(files, 1):
        before = is_kept(f, scorer)
        s, a = kept_scores(f, scorer, old, minutes)
        parts.append(s)
        announced.append(a)
        new_parts += not before
        if not before and (new_parts % 10 == 0 or i == len(files)):
            log.info("scored %d of %d pumps, about %.0f minutes left", i, len(files), (time.time() - t0) / new_parts * (len(files) - i) / 60)
    coins = np.array([f.stem.split("_")[-3] for f in files])
    years = np.array([f.stem.split("_")[-2][:4] for f in files])
    detectors, found = measure(parts, announced, coins, years, np.array([c not in trained for c in coins]))
    fused = [p["fused"] for p in parts]
    r = {"events": len(files), "coins": len(set(coins)), "on_new_coins": int(sum(c not in trained for c in coins)), "detectors": detectors,
         "names": names_of(files, fused, announced, limit_of(fused, cfg()["budget_per_day"]))}
    f, budget = detectors["fused"], cfg()["budget_against_price_only"]
    strict = {n: np.array([np.isfinite(found_at(x[n], a, limit)) for x, a in zip(parts, announced)], float) for n in ("fused", "price_only") for limit in [limit_of([x[n] for x in parts], budget)]}
    r["by_list"] = {} if held is None else {n: {"pumps": int(m.sum()), "fused": round(float(found["fused"][m].mean()), 3), "price_only": round(float(found["price_only"][m].mean()), 3)}
                                            for n in lists.READERS for m in [np.array([n in h.split("+") for h in held])] if m.any()}
    limits = evaluate.bootstrap_days(strict["fused"] - strict["price_only"], coins, config.load("models")["evaluation"]["bootstrap"])
    r["H-V1"] = {"above_chance_ci95": f["above_chance_ci95"], "pass": f["above_chance_ci95"][0] > 0}
    r["H-V2"] = {"budget_per_day": budget, "found": round(float(strict["fused"].mean()), 3), "price_only": round(float(strict["price_only"].mean()), 3), "difference": round(float((strict["fused"] - strict["price_only"]).mean()), 3), "ci95": limits, "pass": limits[0] > 0}
    r["H-V3"] = {"pass": bool(found["fused"].mean() >= found["price_only"].mean() - cfg()["less_than_price_only"] - 1e-9)}
    r["H-V4"] = {n: detectors[n]["above_chance_ci95"] for n in old} | {"pass": all(detectors[n]["above_chance_ci95"][0] > 0 for n in old)}
    r["H-V5"] = {"right_of_named": r["names"]["right_of_named"], "pass": (r["names"]["right_of_named"] or 0) >= cfg()["min_right_names"]} if r["names"] else {"right_of_named": None, "pass": False}
    return r


def table(r):
    """The detectors, the hypotheses and the names."""
    word, ci = lambda h: "passed" if h["pass"] else "**FAILED**", lambda c: f"[{c[0]:+.3f}, {c[1]:+.3f}]"
    lines = ["| Detector | Found (95% CI) | On new coins | Chance | Minus chance | Limit per coin |", "|---|---|---|---|---|---|"]
    lines += [f"| {'**Integrity Score**' if n == 'fused' else n} | {d['recall']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}] | {'-' if d['new_coins'] is None else format(d['new_coins'], '.3f')} | {d['chance']:.3f} | {ci(d['above_chance_ci95'])} | {d['limit_per_coin']:.3f} |" for n, d in r["detectors"].items()]
    lines += ["", f"- H-V1 {word(r['H-V1'])}: found minus chance {ci(r['H-V1']['above_chance_ci95'])}", f"- H-V2 {word(r['H-V2'])}: at {r['H-V2']['budget_per_day']} false episodes per coin-day {r['H-V2']['found']:.3f} against {r['H-V2']['price_only']:.3f} of price only, {ci(r['H-V2']['ci95'])}",
              f"- H-V3 {word(r['H-V3'])}: at most {cfg()['less_than_price_only']} below price only", f"- H-V4 {word(r['H-V4'])}: models that saw only planted events, found minus chance: " + ", ".join(f"{n} {ci(v)}" for n, v in r["H-V4"].items() if n != "pass"),
              f"- H-V5 {word(r['H-V5'])}: right share of the shown names {r['H-V5']['right_of_named']}"]
    x = r["H-V6"]
    if x["events"]:
        lines += [f"- H-V6 {word(x)}: ALERT level of the product, {x['events']} pumps with 15 days before them: ALERT {x['alert']:.3f}, chance {x['chance']:.3f}, minus chance {ci(x['above_chance_ci95'])}; {x['episodes_per_day']:.2f} ALERT episodes per quiet day"]
    else:
        lines += [f"- H-V6 {word(x)}: no pump with a longer history"]
    if r["names"]:
        show = lambda c: ", ".join(f"{n} {v}" for n, v in c.items() if v)
        lines += [f"  - found pumps ({r['names']['asked']}): {show(r['names']['pumps'])}", f"  - false alerts of the quiet days: {show(r['names']['quiet'])}"]
    if r["by_list"]:
        lines += ["", "Found per list (a pump can be in several), Integrity Score and price only: " + "; ".join(f"{n} {x['pumps']} pumps, {x['fused']:.3f} and {x['price_only']:.3f}" for n, x in r["by_list"].items())]
    return lines


def markdown(r):
    f = r["detectors"]["fused"]
    lines = ["# Real data (protocol V2 and V3)", "", f"{'Opened ' + r['opened'] if 'opened' in r else 'REHEARSAL on the pumps of 2019, which are development data; no validation'}, model version {r['model_version']}, names {r['names'] and r['names']['asked']} asked, settings {r['settings']}.",
             f"{r['listed']} pumps are listed for Binance, {r['events']} have complete files, on {r['coins']} coins; {r['on_new_coins']} of them on coins without a pump in the training. 2 false episodes per coin-day.", ""]
    lines += table(r)
    if r.get("other_lists"):
        x = r["other_lists"]
        h = x["H-V2"]
        lines += ["", "## Pumps that only the two other lists hold", "", f"{x['listed']} listed, {x['events']} with complete files, on {x['coins']} coins. **H-V7 {'passed' if h['pass'] else 'FAILED'}:** at {h['budget_per_day']} false episodes per coin-day {h['found']:.3f} against {h['price_only']:.3f} of price only, [{h['ci95'][0]:+.3f}, {h['ci95'][1]:+.3f}]. The lines H-V1 to H-V6 below are shown and decide nothing.", "", *table(x), "", "## Main list, more"]
    lines += ["", "By year (pumps, found): " + ", ".join(f"{y}: {n}, {v:.3f}" for y, (n, v) in f["by_year"].items()), f"First alert, median minutes after the announced time: {f['median_minutes_after_the_announcement']}",
              f"Without complete files ({len(r['without_complete_files'])}): {', '.join(r['without_complete_files']) or '-'}", "", "## Is it only an alarm for volatility? (BTC and ETH, TEST, no verdict)", "",
              "| Coin | ALERT minutes | Share of time in stress hours | ALERT minutes in stress hours | Price rule, as many minutes |", "|---|---|---|---|---|"]
    lines += [f"| {s} | {v['alert_minutes']} | {v['stress_minutes']:.1%} | {v['score']['in_stress']} | {v['price_only']['in_stress']} |" for s, v in r["stress"].items()]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="c03 validate")
    ap.add_argument("cmd", choices=["rehearse", "level", "lists", "ready", "open", "report", "price-check"])
    a = ap.parse_args(argv)
    c03_logging.setup()
    try:
        if a.cmd == "ready":
            scorer, old, _, trained = ready()
            stress_scope()
            print(f"READY. On trial: {judged(scorer)}; models that saw only planted events: {', '.join(old)}; {len(trained)} coins with a pump in the training. The pumps from 2020 onward are still closed.")
            return 0
        if a.cmd == "rehearse":
            print(markdown(rehearse()))
            return 0
        if a.cmd == "lists":
            print(lists.markdown(lists.check()))
            return 0
        if a.cmd == "level":
            from c03.validate import level
            print(level.markdown(level.measure()))
            return 0
        if a.cmd == "price-check":
            from c03.validate import price_check
            print(price_check.markdown(price_check.measure()))
            return 0
        if a.cmd == "report" and not (folder() / "result_pumps.json").exists():
            raise ValueError("the real pumps were not opened yet")
        print(markdown(open_pumps()))
    except ValueError as e:
        print(f"error: {e}")
        return 1
    return 0

"""Does the name of an alert deserve to be shown? python -m c03 pattern dev | test | report (protocol N1).

dev trains the namer on TRAIN, chooses its error rate on DEV and freezes it; test measures once. Finished parts are kept.
"""
import argparse
import logging

import numpy as np
import pandas as pd

from c03.common import config, paths
from c03.common import logging as c03_logging
from c03.common.hashing import sha256_config
from c03.engine import registry
from c03.engine.evidence import Planted, ci, past_scores, planted_states
from c03.features.trade_features import feature_names
from c03.models.base import read_json, write_json
from c03.pattern import namer as naming
from c03.pattern.namer import NONE, Namer
from c03.scoring import integrity
from c03.similar import index as similar

log = logging.getLogger("c03.pattern")
STRETCH = 96                                                                   # the learned vector of the comparison looks back this far


def folder():
    return paths.models_dir() / "pattern"


def settings():
    return sha256_config(config.load("pattern"))[:12]


def frozen():
    """The decision made on DEV; None while there is none for the present settings."""
    f = folder() / "frozen.json"
    r = read_json(folder(), "frozen.json") if f.exists() else None
    return r if r and r["settings"] == settings() else None


def _minute(date, minute):
    return int(pd.Timestamp(date).timestamp() // 60) + int(minute)


# ------------------------------------------------------------------ what it learns from
def event_minutes(planted):
    """Every minute of every planted event: (stretches, minute since 1970, family, event id, date)."""
    w, rows = [], []
    for e in planted.events.itertuples():
        for m in range(e.start_minute, e.end_minute):
            x = planted.window(e, m)
            if np.isfinite(x).all():
                w.append(x)
                rows.append((_minute(e.date, m), e.family, e.event_id, e.date))
    return np.stack(w), pd.DataFrame(rows, columns=["minute", "family", "event", "date"])


def normal_minutes():
    """Untouched TRAIN minutes, half of them drawn from the busiest ones."""
    s, cfg, rng, symbols = config.load("splits")["splits"]["TRAIN"], config.load("pattern")["normal"], np.random.default_rng(0), config.load("data")["symbols"]
    w, rows = [], []
    for symbol in symbols:
        t, z, ends = _history(symbol, s["start"], s["end"])
        loud = pd.Series(np.abs(naming.squash(z)).mean(axis=1)).rolling(5, min_periods=1).mean().to_numpy()[ends]
        busy = ends[loud >= np.quantile(loud, 1 - cfg["busy_share"])]
        for pool, n in ((ends, cfg["random"]), (busy, cfg["busy"])):
            at = rng.choice(pool, min(n // len(symbols), len(pool)), replace=False)
            w.append(z[at[:, None] + np.arange(1 - STRETCH, 1)])
            rows.append(pd.DataFrame({"minute": t[at], "family": NONE, "event": [f"{symbol}-{m}" for m in t[at]], "date": pd.to_datetime(t[at] * 60, unit="s").strftime("%Y-%m-%d")}))
    return np.concatenate(w), pd.concat(rows, ignore_index=True)


def _history(symbol, start, end):
    """(minutes since 1970, features, rows that have a complete stretch before them) of a period."""
    t = pd.read_parquet(paths.data_dir() / "features" / f"{symbol}.parquet", columns=["ts_utc", *feature_names()],
                        filters=[("ts_utc", ">=", pd.Timestamp(start, tz="UTC") - pd.Timedelta(minutes=STRETCH)), ("ts_utc", "<", pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1))])
    z, minute = t[feature_names()].to_numpy(np.float32), pd.DatetimeIndex(t["ts_utc"]).as_unit("s").asi8 // 60
    bad = np.r_[0, np.cumsum(np.isnan(z).any(axis=1))]
    ends = np.arange(STRETCH - 1, len(z))
    return minute, z, ends[(bad[ends + 1] == bad[ends - STRETCH + 1]) & (minute[ends] - minute[ends - STRETCH + 1] == STRETCH - 1)]


def training_table():
    planted, normal = event_minutes(Planted("TRAIN")), normal_minutes()
    log.info("training on %d minutes of %d planted events and %d untouched minutes", len(planted[1]), planted[1]["event"].nunique(), len(normal[1]))
    return np.concatenate([planted[0], normal[0]]), pd.concat([planted[1], normal[1]], ignore_index=True)


def fit(windows, t, leave_out=None):
    return Namer.fit(naming.describe(windows, t["minute"].to_numpy()), t["family"], t["event"], t["date"], leave_out)


# ------------------------------------------------------------------ what it is asked
def alerts_on_events(planted, real=None):
    """One row per alert that touches a planted event: its asked minute and the true family."""
    gap, grace = config.load("scoring")["episode_gap_minutes"], config.load("models")["evaluation"]["grace_minutes"]
    w, rows, events = [], [], planted.events
    for symbol, date, d, p, state in planted_states(planted, real):
        mine = events[(events["symbol"] == symbol) & (events["date"] == date)]
        for a, b in integrity.episodes(state == "ALERT", gap):
            hit = mine[(mine["start_minute"] <= b) & (mine["end_minute"] + grace > a)]
            m = a + naming.asked_minute(p[a:b + 1], state[a:b + 1] == "ALERT")
            x = d["z"][200 + m + 1 - STRETCH:201 + m]
            if len(hit) and np.isfinite(x).all():
                w.append(x)
                rows.append((_minute(date, m), hit["family"].iloc[0], hit["event_id"].iloc[0], date))
    return np.array(w, np.float32).reshape(-1, STRETCH, len(planted.names)), pd.DataFrame(rows, columns=["minute", "family", "event", "date"])


def real_alerts(split):
    """The asked minutes of the alerts of the untouched days. Nobody knows what they really were."""
    s, gap, w, rows = config.load("splits")["splits"][split], config.load("scoring")["episode_gap_minutes"], [], []
    for symbol in config.load("data")["symbols"]:
        t = past_scores(symbol)
        t = t[(t["ts_utc"] >= s["start"]) & (t["ts_utc"] < pd.Timestamp(s["end"], tz="UTC") + pd.Timedelta(days=1))].reset_index(drop=True)
        alert = (t["p"] <= t["alert"]).to_numpy()
        at = [a + naming.asked_minute(t["p"].to_numpy()[a:b + 1], alert[a:b + 1]) for a, b in integrity.episodes(alert, gap)]
        asked = pd.DatetimeIndex(t["ts_utc"]).as_unit("s").asi8[at] // 60
        minute, z, ends = _history(symbol, s["start"], s["end"])
        ends = ends[np.isin(minute[ends], asked)]
        w.append(z[ends[:, None] + np.arange(1 - STRETCH, 1)])
        rows.append(minute[ends])
    w, m = np.concatenate(w), np.concatenate(rows)
    pick = np.sort(np.random.default_rng(0).permutation(len(m))[: config.load("pattern")["max_real_alerts"]])
    return w[pick], m[pick]


# ------------------------------------------------------------------ the numbers
def judge(names, truth):
    """Share of alerts with a name, share of right names among them, and both together."""
    given = np.array([n is not None for n in names], bool)
    right = given & (names == truth)
    return {"alerts": len(names), "named": round(float(given.mean()), 3) if len(names) else None, "right_of_named": round(float(right.sum() / given.sum()), 3) if given.any() else None, "named_and_right": round(float(right.mean()), 3) if len(names) else None}


def by_family(names, truth):
    return {f: judge(names[truth == f], truth[truth == f]) for f in sorted(set(truth))}


def choose(values, truth):
    """The error rate of protocol N1: most alerts named and right, among those with enough right names; None if there is none."""
    cfg = config.load("pattern")
    table = {str(a): judge(naming.names_at(values, a), truth) for a in cfg["alphas"]}
    good = [a for a in cfg["alphas"] if (table[str(a)]["right_of_named"] or 0) >= cfg["min_right"]]
    return (max(good, key=lambda a: (table[str(a)]["named_and_right"], -a)) if good else None), table


def vote(vector, known, family, windows):
    """Most frequent family of the nearest planted events, one stretch per event; the nearest one decides a tie."""
    i = similar.Index(vector(known), np.zeros(len(known)), np.zeros(len(known)))
    near = np.argsort(-(i.v @ i._scaled(vector(windows)).T), axis=0)[: config.load("pattern")["neighbours"]]
    return np.array([pd.Series(family[n]).mode()[0] if pd.Series(family[n]).value_counts().iloc[0] > 1 else family[n[0]] for n in near.T], object)


def forced(namer, windows, t, train, scorer):
    """Everybody has to answer: the classifier, the votes of the similar moments and the most frequent pattern."""
    known = train[1][train[1]["family"] != NONE].drop_duplicates("event", keep="last").index.to_numpy()                          # every planted TRAIN event at its last minute
    truth, family = t["family"].to_numpy(object), train[1]["family"].to_numpy(object)[known]
    answers = {"classifier": namer.closest(naming.describe(windows, t["minute"].to_numpy())), "vote, without learning": vote(similar.plain_vector, train[0][known], family, windows)}
    if "sequence_transformer" in scorer.detectors:
        answers["vote, learned space"] = vote(lambda x: similar.learned_vector(scorer, x), train[0][known], family, windows)
    answers["always the most frequent"] = np.full(len(t), pd.Series(truth).mode()[0], object)
    limits = ci((answers["classifier"] == truth).astype(float) - (answers["vote, without learning"] == truth), t["date"])
    return {n: round(float((a == truth).mean()), 3) for n, a in answers.items()}, {"difference_ci95": limits, "pass": limits[0] > 0}


def names_of_real(namer, alpha, split):
    w, m = real_alerts(split)
    names = namer.name(naming.describe(w, m), alpha) if len(m) else np.array([], object)
    return {"alerts": len(names), "names": {naming.label(n): int((names == n).sum()) if n else int(sum(x is None for x in names)) for n in [*naming.classes()[:-1], None]}}


def measure_dev():
    train = training_table()
    namer = fit(*train)
    planted = Planted("DEV", registry.current()).score(week=True)
    w, t = alerts_on_events(planted)
    if not len(t):
        raise ValueError("no planted DEV event raised an alert")
    truth, x = t["family"].to_numpy(object), naming.describe(w, t["minute"].to_numpy())
    values = namer.table(x)[1]
    alpha, table = choose(values, truth)
    shown = alpha if alpha is not None else max(config.load("pattern")["alphas"])
    names = naming.names_at(values, shown)
    r = {"split": "DEV", "settings": settings(), "alpha": alpha, "alphas": table, "H-N1": judge(names, truth) | {"pass": alpha is not None}, "by_family": by_family(names, truth)}
    r["forced"], r["H-N2"] = forced(namer, w, t, train, planted.scorer)
    r["left_out"] = {}
    for f in sorted(set(truth)):
        log.info("training without %s", f)
        r["left_out"][f] = judge(fit(*train, leave_out=f).name(x[truth == f], shown), truth[truth == f])["named"]
    r["real_alerts"] = names_of_real(namer, shown, "DEV")
    namer.save(folder() / settings(), {"settings": settings(), "alpha": alpha, "trained_on": "planted TRAIN events, version A"})
    write_json(folder(), "frozen.json", {"settings": settings(), "alpha": alpha})
    return r


def measure_test():
    alpha, namer = frozen()["alpha"], Namer.load(folder() / settings())
    cfg, monthly = config.load("pattern"), bool(integrity.active().get("adopted"))
    r = {"split": "TEST", "settings": settings(), "alpha": alpha}
    for name, version, kind in (("A", "A", None), ("B", "B", None), ("F8", "A", "fake_breakout")):
        log.info("TEST, planted days %s", name)
        planted = Planted("TEST", None if monthly else registry.current(), version, kind).score(week=not monthly)
        w, t = alerts_on_events(planted)
        if not len(t):
            r[name] = judge(np.array([], object), np.array([], object))
            continue
        truth, x = t["family"].to_numpy(object), naming.describe(w, t["minute"].to_numpy())
        names = namer.name(x, alpha)
        r[name] = judge(names, truth)
        if name == "A":
            r["by_family"] = by_family(names, truth)
            r["forced"], r["H-N2"] = forced(namer, w, t, training_table(), planted.scorer_of(config.load("splits")["splits"]["TEST"]["start"]))
        if name == "F8":
            r["F8_names"] = {naming.label(n): int(sum(x == n for x in names)) for n in sorted({n for n in names if n})}
    enough = lambda x, limit: {"value": x, "pass": x is not None and x >= limit}
    r["H-N1"], r["H-N4"] = enough(r["A"]["right_of_named"], cfg["min_right"]), enough(r["B"]["right_of_named"], 0.7)
    r["H-N3"] = enough(None if r["F8"]["named"] is None else round(1 - r["F8"]["named"], 3), 0.5)
    r["real_alerts"] = names_of_real(namer, alpha, "TEST")
    return r


def markdown(r):
    word = lambda h: "passed" if h["pass"] else "**FAILED**"
    show = lambda j: f"{j['named']:.0%} get a name, {'-' if j['right_of_named'] is None else format(j['right_of_named'], '.0%')} of the names are right ({j['alerts']} alerts)" if j["named"] is not None else "no alert"
    dev = r["split"] == "DEV"
    a = r["H-N1"] if dev else r["A"]
    lines = [f"### Names of patterns, {r['split']} (protocol N1, settings {r['settings']}, alpha {r['alpha']})", "", f"- H-N1 {word(r['H-N1'])}: {show(a)}"]
    if dev:
        lines += [f"  - alpha {k}: {show(v)}" for k, v in r["alphas"].items()]
    lines.append(f"- H-N2 {word(r['H-N2'])}: classifier minus vote without learning {r['H-N2']['difference_ci95']}; everybody has to answer: " + ", ".join(f"{n} {v:.0%}" for n, v in r["forced"].items()))
    if dev:
        lines.append("- Pattern left out of the training, share that still gets a (wrong) name: " + ", ".join(f"{f} {'-' if v is None else format(v, '.0%')}" for f, v in r["left_out"].items()))
    else:
        lines += [f"- H-N3 {word(r['H-N3'])}: no name for {r['H-N3']['value']} of the F8 alerts; names that were given: {r['F8_names'] if 'F8_names' in r else {}}", f"- H-N4 {word(r['H-N4'])}: version B: {show(r['B'])}"]
    lines += ["", "| Pattern | Alerts | Named | Right of the named |", "|---|---|---|---|", *(f"| {f} | {j['alerts']} | {j['named']} | {j['right_of_named']} |" for f, j in r["by_family"].items()), "",
              f"Real alerts of untouched days ({r['real_alerts']['alerts']}, no truth is known): " + ", ".join(f"{n} {v}" for n, v in r["real_alerts"]["names"].items()), ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="c03 pattern")
    ap.add_argument("cmd", choices=["dev", "test", "report"])
    a = ap.parse_args(argv)
    c03_logging.setup()
    results = {s: read_json(folder(), f"result_{s}.json") for s in ("dev", "test") if (folder() / f"result_{s}.json").exists()}
    try:
        if a.cmd == "test":
            if not (integrity.folder() / "result_test.json").exists():
                raise ValueError("the score was not opened on TEST yet: TEST stays closed")
            if frozen() is None:
                raise ValueError("run `python -m c03 pattern dev` first")
            if frozen()["alpha"] is None:
                raise ValueError("no error rate reached enough right names on DEV: TEST stays closed for the names (protocol N1)")
        if a.cmd == "dev" and "test" in results:
            raise ValueError("the names were already measured on TEST: nothing may change")
        if a.cmd != "report" and results.get(a.cmd, {}).get("settings") != settings():
            results[a.cmd] = {"dev": measure_dev, "test": measure_test}[a.cmd]()
            write_json(folder(), f"result_{a.cmd}.json", results[a.cmd])
    except ValueError as e:
        print(f"error: {e}")
        return 1
    if not results:
        raise FileNotFoundError("no result yet: run `python -m c03 pattern dev`")
    print("\n".join(markdown(results[s]) for s in ("dev", "test") if s in results))
    return 0

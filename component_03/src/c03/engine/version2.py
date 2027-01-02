"""Version 2 of two parts that failed on TEST (protocol N2): python -m c03 version2 dev | round2 | december-ready | december | report.

  the ALERT level   adaptive and a little stricter, so that the months and the number of alerts per day both hold (H-S7)
  the names         "no clear match" more often for patterns that nobody has shown (H-N3)
Chosen on TRAIN, DEV and CAL. The Integrity Score itself is not changed. Nothing is released here: that needs the days of December 2026.
"""
import argparse
import logging
from itertools import product

import numpy as np
import pandas as pd

from c03.common import config, paths
from c03.common import logging as c03_logging
from c03.common.hashing import sha256_config
from c03.engine import registry
from c03.engine.evidence import Planted, past_scores
from c03.models.base import read_json, write_json
from c03.pattern import gate, study
from c03.pattern import namer as naming
from c03.scoring import integrity, monthly, run

log = logging.getLogger("c03.engine")


def folder():
    return paths.models_dir() / "version2"


def settings():
    return sha256_config({"own": config.load("version2"), "names": config.load("pattern"), "score": config.load("scoring")})[:12]


def planted_dev():
    """The planted DEV days with the scores of the released version and of the week before; finished days are kept."""
    planted = Planted("DEV", registry.current())
    place = folder() / f"planted_{planted.scorer.about['version']}"
    place.mkdir(parents=True, exist_ok=True)
    days = planted.days
    for i, (key, d) in enumerate(days.items(), 1):
        f = place / f"{key[0]}_{key[1]}.npz"
        if not f.exists():
            planted.days = {key: d}
            planted.score(week=True)
            with open(f.with_suffix(".part"), "wb") as o:
                np.savez(o, day=d["score"]["fused"], week=d["week"])
            f.with_suffix(".part").replace(f)
            log.info("planted day %d of %d is scored", i, len(days))
        with np.load(f) as x:
            d["score"], d["week"] = {"fused": x["day"]}, x["week"]
    planted.days = days
    return planted


# ------------------------------------------------------------------ the ALERT level
def levels():
    c = config.load("version2")["level"]
    return [round(c["from"] + k * c["step"], 6) for k in range(int(round((c["to"] - c["from"]) / c["step"])) + 1)]


def paths_of(tables, level, floor):
    """The adaptive level of every real minute, with a floor."""
    step = config.load("scoring")["aci_step"]
    return {s: integrity.adaptive_level(t["p"].to_numpy(), level, step, floor=floor) for s, t in tables.items()}


def burden(tables, level, adaptive, first, last, path=None):
    """Months inside the band and episodes per day of one period (months, both included)."""
    gap, ratios, n, days = config.load("scoring")["episode_gap_minutes"], [], 0, 0.0
    for s, t in tables.items():
        p = t["p"].to_numpy()
        hit, ok, m = p <= (path[s] if path else integrity.level_path(p, level, adaptive)), ~np.isnan(p), t["month"].to_numpy()
        use = (m >= first) & (m <= last)
        ratios += monthly.month_table(t[use], hit[use], ok[use], level)["all"].tolist()
        n, days = n + len(integrity.episodes(hit & use, gap)), days + (ok & use).sum() / 1440
    r = np.array(ratios)
    return {"months": len(r), "inside": int(((r >= monthly.LOW) & (r <= monthly.HIGH)).sum()), "episodes_per_day": round(float(n / max(days, 1e-9)), 3)}


def found(planted, tables, level, adaptive, path=None, floor=0.0, alone=False):
    """Planted events with an ALERT minute. The adaptive level starts the day where the real minutes before it had left it.

    alone: every event is judged as if it were the only one of its day, as the planted days hold eight of them."""
    grace, week = config.load("models")["evaluation"]["grace_minutes"], config.load("scoring")["reference_days"] * 1440
    start, out, step = {}, np.zeros(len(planted.events), bool), config.load("scoring")["aci_step"]
    for s, t in tables.items():
        start[s] = (t["ts_utc"], path[s] if path else integrity.level_path(t["p"].to_numpy(), level, adaptive))
    alert, values = {}, {}
    for (symbol, date), d in planted.days.items():
        p = integrity.p_values(np.r_[d["week"][-week:], d["score"]["fused"]])[-1440:]
        times, path_real = start[symbol]
        k = min(int(np.searchsorted(times, pd.Timestamp(date, tz="UTC"))), len(path_real) - 1)
        values[symbol, date] = p, path_real[k:k + 1440]
        alert[symbol, date] = p <= (integrity.adaptive_level(p, level, step, path_real[k], floor) if adaptive else level)
    for i, e in enumerate(planted.events.itertuples()):
        if alone and adaptive:
            p, real = values[e.symbol, e.date]
            own = integrity.adaptive_level(p[e.start_minute:e.end_minute + grace], level, step, real[min(e.start_minute, len(real) - 1)], floor)
            out[i] = (p[e.start_minute:e.end_minute + grace] <= own).any()
        else:
            out[i] = alert[e.symbol, e.date][e.start_minute:e.end_minute + grace].any()
    return out


def real_minutes():
    return {x: (t := past_scores(x)).assign(month=t["ts_utc"].dt.strftime("%Y-%m")) for x in config.load("data")["symbols"]}


def fits(b):
    """b: {period: burden}. The rule of protocol N2, section 2."""
    c = config.load("version2")["level"]
    return all(x["episodes_per_day"] <= c["episodes_per_day"] for x in b.values()) and sum(x["inside"] for x in b.values()) >= c["months_inside"] * sum(x["months"] for x in b.values())


def choose_level(planted):
    c, s, old = config.load("version2")["level"], config.load("splits")["splits"], integrity.active()["levels"]
    tables = real_minutes()
    month = lambda split: (s[split]["start"][:7], s[split]["end"][:7])
    early = {x: t[t["ts_utc"] < pd.Timestamp(s["TEST"]["start"], tz="UTC")] for x, t in tables.items()}                       # nothing below chooses with TEST
    look = lambda level, adaptive, data=early: {n: burden(data, level, adaptive, *month(n)) for n in ("DEV", "CAL")}
    table = {str(v): look(v, True) for v in levels()}
    good = [v for v in levels() if fits(table[str(v)])]
    r = {"released": {"alert": old["alert"], "adaptive": old["adaptive"], **look(old["alert"], old["adaptive"]), "recall": round(float(found(planted, early, old["alert"], old["adaptive"]).mean()), 3)}, "table": table, "chosen": None, "pass": False}
    if good:
        level = max(good)
        recall = round(float(found(planted, early, level, True).mean()), 3)
        r |= {"chosen": {"alert": level, "watch": round(level * old["watch"] / old["alert"], 6), "adaptive": True}, "recall": recall, "pass": bool(recall >= r["released"]["recall"] - c["max_recall_loss"] - 1e-9)}
        if run.is_opened():
            r["TEST, second look"] = {"released": burden(tables, old["alert"], old["adaptive"], *month("TEST")), "version 2": burden(tables, level, True, *month("TEST"))}
    return r


# ------------------------------------------------------------------ the names
def settings_of_names():
    c = config.load("version2")["names"]
    return list(product(c["mixed"], c["alphas"], c["strange"]))


def all_names(trees, distance, x):
    """{(alpha, strange): names} of one set of trees."""
    c, values, known = config.load("version2")["names"], trees.table(x)[1], {}

    def p(given):
        out = np.zeros(len(x))
        for f in {n for n in given if n is not None}:
            if f not in known:
                known[f] = distance.p_value(x, np.full(len(x), f, object))
            out[given == f] = known[f][given == f]
        return out
    return {(a, b): gate.names(values, x, distance, a, b, p) for a, b in product(c["alphas"], c["strange"])}


def choose_names(planted):
    c, (w, t) = config.load("version2")["names"], study.training_table()
    x = naming.describe(w, t["minute"].to_numpy())
    asked, u = study.alerts_on_events(planted)
    if not len(u):
        raise ValueError("no planted DEV event raised an alert")
    q, truth = naming.describe(asked, u["minute"].to_numpy()), u["family"].to_numpy(object)
    families = sorted(set(t["family"]) - {naming.NONE})
    distance = {f: gate.Distance.fit(x[(t["family"] != f).to_numpy()], t[t["family"] != f]) for f in [None, *families]}
    rows, kept = [], {}
    for mixed in c["mixed"]:
        kept[mixed] = gate.fit_trees(x, t, mixed)
        known = all_names(kept[mixed], distance[None], q)
        refused = {}
        for f in families:
            log.info("names without %s%s", f, ", with mixtures" if mixed else "")
            if (truth == f).any():
                refused[f] = {k: float(np.mean([n is None for n in v])) for k, v in all_names(gate.fit_trees(x, t, mixed, f), distance[f], q[truth == f]).items()}
        for (a, b), names in known.items():
            j, by = study.judge(names, truth), {f: round(v[a, b], 3) for f, v in refused.items()}
            rows.append({"mixed": mixed, "alpha": a, "strange": b, **j, "refused": round(float(np.mean(list(by.values()))), 3), "refused_by_pattern": by,
                         "fits": bool((j["right_of_named"] or 0) >= c["min_right"] and j["named_and_right"] >= c["min_named_and_right"])})
    one = next(r for r in rows if (r["mixed"], r["alpha"], r["strange"]) == (False, 0.1, 0))
    good = [r for r in rows if r["fits"]]
    best = max((r["refused"] for r in good), default=0.0)
    chosen = next((r for r in good if r["refused"] >= best - c["tie"]), None)
    return {"alerts": len(u), "version 1": one, "settings": rows, "chosen": chosen, "pass": bool(chosen and chosen["refused"] >= c["min_refused"])}


def measure():
    planted = planted_dev()
    stamp = {"settings": settings(), "model_version": planted.scorer.about["version"]}
    part = folder() / "part_dev.json"
    r = read_json(folder(), part.name) if part.exists() else {}
    r = r if {k: r.get(k) for k in stamp} == stamp else dict(stamp)
    for name, do in (("level", choose_level), ("names", choose_names)):
        if name not in r:
            r[name] = do(planted)
            write_json(folder(), part.name, r)
    write_json(folder(), "result_dev.json", r)
    return r


# ------------------------------------------------------------------ round 2 (protocol N2, section 6)
def level_with_floor(planted):
    c, s, old = config.load("version2_round2")["level"], config.load("splits")["splits"], integrity.active()["levels"]
    tables = {x: t[t["ts_utc"] < pd.Timestamp(s["TEST"]["start"], tz="UTC")] for x, t in real_minutes().items()}
    month, rows = lambda split: (s[split]["start"][:7], s[split]["end"][:7]), []
    released = found(planted, tables, old["alert"], old["adaptive"])
    for floor in c["floors"]:
        for k in range(int(round((c["to"] - c["from"]) / c["step"])) + 1):
            level = round(c["from"] + k * c["step"], 6)
            path = paths_of(tables, level, floor)
            b = {n: burden(tables, level, True, *month(n), path) for n in ("DEV", "CAL")}
            rows.append({"floor": floor, "alert": level, **b, "fits": bool(fits(b)), "recall": round(float(found(planted, tables, level, True, path, floor).mean()), 3),
                         "recall_alone": round(float(found(planted, tables, level, True, path, floor, alone=True).mean()), 3)})
        log.info("floor %s is measured", floor)
    good = [r for r in rows if r["fits"]]
    chosen = max(good, key=lambda r: r["recall"]) if good else None
    return {"released_recall": round(float(released.mean()), 3), "rows": rows, "chosen": chosen, "pass": bool(chosen and chosen["recall"] >= released.mean() - config.load("version2")["level"]["max_recall_loss"] - 1e-9)}


def names_at_floor(rows, floor):
    """The setting that refuses most left-out patterns while it keeps `floor` of the known alerts named and right."""
    c = config.load("version2")["names"]
    good = [r for r in rows if r["named_and_right"] >= floor and (r["right_of_named"] or 0) >= c["min_right"]]
    best = max((r["refused"] for r in good), default=0.0)
    return next((r for r in good if r["refused"] >= best - c["tie"]), None)


def round2():
    f, c = folder() / "result_round2.json", config.load("version2_round2")
    if not (folder() / "result_dev.json").exists():
        raise ValueError("run `python -m c03 version2 dev` first")
    first = read_json(folder(), "result_dev.json")
    stamp = {"settings": first["settings"], "round2": sha256_config(c)[:12], "model_version": first["model_version"]}
    if first["settings"] != settings():
        raise ValueError("the stored result of round 1 belongs to other settings")
    if f.exists() and {k: read_json(folder(), f.name).get(k) for k in stamp} == stamp:
        return read_json(folder(), f.name)
    rows, n = first["names"]["settings"], c["names"]
    chosen = names_at_floor(rows, n["min_named_and_right"])
    names = {"alerts": first["names"]["alerts"], "version 1": first["names"]["version 1"], "floors": {str(x): names_at_floor(rows, x) for x in n["shown_floors"]}, "chosen": chosen,
             "pass": bool(chosen and chosen["refused"] >= config.load("version2")["names"]["min_refused"])}
    r = {**stamp, "names": names, "level": level_with_floor(planted_dev())}
    write_json(folder(), f.name, r)
    return r


def markdown_round2(r):
    a, n, word = r["level"], r["names"], lambda ok: "goes on to December" if ok else "**NOT good enough, version 1 stays**"
    show = lambda b: f"{b['inside']} of {b['months']} months, {b['episodes_per_day']:.2f} a day"
    lines = [f"# Version 2, round 2 on DEV and CAL (protocol N2, section 6, settings {r['round2']}, model version {r['model_version']})", "", f"## ALERT level with a floor: {word(a['pass'])}", "", f"Released level: {a['released_recall']:.3f} of the planted DEV events get an ALERT.", "",
             "| Floor | Level | DEV: months inside, episodes | CAL | Fits | Planted events with an ALERT | ... each event alone |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {x['floor']} | {x['alert']}{' **chosen**' if x == a['chosen'] else ''} | {show(x['DEV'])} | {show(x['CAL'])} | {'yes' if x['fits'] else 'no'} | {x['recall']:.3f} | {x['recall_alone']:.3f} |" for x in a["rows"]]
    lines += ["", f"## Names: {word(n['pass'])}", "", f"{n['alerts']} alerts on known patterns. For every floor the setting that refuses most left-out patterns.", "", "| At least named and right | Mixtures, alpha, strange | Get a name | Right of the named | Named and right | Left-out patterns without a name | By pattern |", "|---|---|---|---|---|---|---|"]
    for k, x in [("version 1", n["version 1"]), *n["floors"].items()]:
        lines.append(f"| {k} | none |" if x is None else f"| {k}{' **chosen**' if x == n['chosen'] else ''} | {'yes' if x['mixed'] else 'no'}, {x['alpha']}, {x['strange']} | {x['named']:.0%} | {x['right_of_named'] or 0:.0%} | {x['named_and_right']:.0%} | {x['refused']:.0%} | " + ", ".join(f"{f[:2]} {v:.0%}" for f, v in x["refused_by_pattern"].items()) + " |")
    return "\n".join(lines)


def markdown(r):
    a, n, word = r["level"], r["names"], lambda ok: "goes on to December" if ok else "**NOT good enough, version 1 stays**"
    show = lambda b: f"{b['inside']} of {b['months']} months, {b['episodes_per_day']:.2f} a day"
    lines = [f"# Version 2 on DEV and CAL (protocol N2, settings {r['settings']}, model version {r['model_version']})", "", f"## ALERT level: {word(a['pass'])}", "", "| Level | DEV: months inside, episodes | CAL | Planted DEV events with an ALERT |", "|---|---|---|---|",
             f"| released, {'adaptive' if a['released']['adaptive'] else 'fixed'} {a['released']['alert']} | {show(a['released']['DEV'])} | {show(a['released']['CAL'])} | {a['released']['recall']:.3f} |"]
    for level, b in a["table"].items():
        mine = a["chosen"] and float(level) == a["chosen"]["alert"]
        lines.append(f"| adaptive {level}{' **chosen**' if mine else ''} | {show(b['DEV'])} | {show(b['CAL'])} | {format(a['recall'], '.3f') if mine else ''} |")
    if "TEST, second look" in a:
        lines += ["", "TEST, a second look and no proof: " + "; ".join(f"{k}: {show(b)}" for k, b in a["TEST, second look"].items())]
    lines += ["", f"## Names: {word(n['pass'])}", "", f"{n['alerts']} alerts on planted DEV events.", "", "| Mixtures | Alpha | Strange | Get a name | Right of the named | Named and right | Left-out patterns without a name |", "|---|---|---|---|---|---|---|"]
    top = sorted((x for x in n["settings"] if x["fits"]), key=lambda x: -x["refused"])[:8]
    row = lambda x, mark="": f"| {'yes' if x['mixed'] else 'no'} | {x['alpha']} | {x['strange']} | {x['named']:.0%} | {x['right_of_named'] or 0:.0%} | {x['named_and_right']:.0%} | {x['refused']:.0%}{mark} |"
    lines += [row(n["version 1"], " (version 1)")] + [row(x, " **chosen**" if x == n["chosen"] else "") for x in top]
    if n["chosen"] and n["chosen"] not in top:
        lines.append(row(n["chosen"], " **chosen**"))
    for k, x in (("version 1", n["version 1"]), ("chosen", n["chosen"])):
        if x:
            lines.append(f"\nWithout a name when left out of the training, {k}: " + ", ".join(f"{f} {v:.0%}" for f, v in x["refused_by_pattern"].items()))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="c03 version2")
    ap.add_argument("cmd", choices=["dev", "round2", "december-ready", "december", "report"])
    a = ap.parse_args(argv)
    c03_logging.setup()
    f = folder() / "result_dev.json"
    try:
        if a.cmd.startswith("december"):
            from c03.engine import december
            if a.cmd == "december":
                print(december.markdown(december.measure()))
            else:
                print(f"READY: {december.ready()[2]}. December 2026 is still closed.")
            return 0
        if a.cmd == "round2":
            print(markdown_round2(round2()))
            return 0
        r = read_json(folder(), f.name) if f.exists() else None
        if a.cmd == "dev" and (r is None or r["settings"] != settings()):
            r = measure()
        if r is None:
            raise ValueError("no result yet: run `python -m c03 version2 dev`")
    except ValueError as e:
        print(f"error: {e}")
        return 1
    print(markdown(r))
    return 0

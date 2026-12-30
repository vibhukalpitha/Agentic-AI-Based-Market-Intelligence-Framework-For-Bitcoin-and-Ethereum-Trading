"""Why do some months get too many alerts, and would another reference help? python -m c03 score monthly (protocol H7). Reads stored scores only.

The score and its level stay as they are. Months of TEST are used for the explanation (part A) and never for the comparison (part B).
"""
import numpy as np
import pandas as pd

from c03.common import config
from c03.models import evaluate
from c03.models.base import write_json
from c03.scoring import integrity, run

START, LOW, HIGH, WORST = 7, 0.7, 1.3, 3                 # first days of a month, the band of H-S7, days that are left out in part A2
WAYS = {"fixed, 7 days (as released)": (7, False), "adaptive, 7 days": (7, True), "fixed, 14 days": (14, False), "fixed, 28 days": (28, False)}


def month_table(t, hit, ok, level):
    """One row per month: ALERT share over the planned one, in the first days, afterwards, and without the worst days."""
    d = pd.DataFrame({"at": t["ts_utc"], "hit": hit, "ok": ok})
    d["month"], d["day"] = d["at"].dt.strftime("%Y-%m"), d["at"].dt.day
    ratio = lambda g: g["hit"].sum() / max(g["ok"].sum(), 1) / level
    rows = []
    for m, g in d.groupby("month"):
        worst = g.groupby("day")["hit"].sum().nlargest(WORST).index
        rows.append({"month": m, "all": ratio(g), "first": ratio(g[g["day"] <= START]), "later": ratio(g[g["day"] > START]), "without_worst": ratio(g[~g["day"].isin(worst)])})
    return pd.DataFrame(rows)


def alerts(t, days, adaptive, level):
    """(ALERT, has an answer) of every minute. The released way uses the stored p-values, the others the stored scores."""
    p = t["p"].to_numpy() if days == config.load("scoring")["reference_days"] else integrity.p_values(t["fused"], minutes=days * 1440)
    return p <= integrity.level_path(p, level, adaptive), ~np.isnan(p)


def explain(tables, level, first, last, skip=0):
    """Part A: does the excess sit in the first days of a month (where the reference still holds scores of the older models), or on a few days?"""
    parts = []
    for symbol, t in tables.items():
        x = month_table(t, *alerts(t, 7, False, level), level)
        parts.append(x[(x["month"] >= first) & (x["month"] <= last)].iloc[skip:].assign(symbol=symbol))
    x = pd.concat(parts, ignore_index=True)
    high = x[x["all"] > HIGH]
    ci = evaluate.bootstrap_days(x["first"] - x["later"], x["month"], config.load("models")["evaluation"]["bootstrap"])
    return {"symbol_months": len(x), "first_days": round(float(x["first"].mean()), 3), "later_days": round(float(x["later"].mean()), 3), "difference_ci95": ci, "holds": ci[0] > 0,
            "too_many": len(high), "too_many_by_later_days_alone": int((high["later"] > HIGH).sum()), "too_many_without_the_worst_days": int((high["without_worst"] > HIGH).sum())}


def compare(tables, level, first, last):
    """Part B: other references at the same level, on the same months."""
    gap, out = config.load("scoring")["episode_gap_minutes"], {}
    for name, (days, adaptive) in WAYS.items():
        ratios, n, answered = [], 0, 0
        for t in tables.values():
            hit, ok = alerts(t, days, adaptive, level)
            m = t["ts_utc"].dt.strftime("%Y-%m").to_numpy()
            use = (m >= first) & (m <= last)
            ratios += month_table(t[use], hit[use], ok[use], level)["all"].tolist()
            n, answered = n + len(integrity.episodes(hit & use, gap)), answered + (ok & use).sum() / 1440
        r = np.array(ratios)
        out[name] = {"symbol_months": len(r), "inside": int(((r >= LOW) & (r <= HIGH)).sum()), "too_many": int((r > HIGH).sum()), "too_few": int((r < LOW).sum()), "all_months": round(float(r.mean()), 3), "episodes_per_day": round(float(n / max(answered, 1e-9)), 2)}
        out[name]["worth_a_test"] = bool(out[name]["inside"] >= 0.8 * len(r) and out[name]["episodes_per_day"] <= config.load("scoring")["alert_budget_per_day"])
    return out


def measure():
    from c03.engine.evidence import past_scores
    s, levels = config.load("splits")["splits"], integrity.active()["levels"]
    tables = {x: past_scores(x) for x in config.load("data")["symbols"]}
    month = lambda split, side: s[split][side][:7]
    third = (pd.Period(month("DEV", "start"), "M") + 2).strftime("%Y-%m")                       # 28 days of reference must exist for every way
    r = {"settings": run.settings(), "level": levels["alert"], "adaptive": levels["adaptive"], "A": {"DEV and CAL": explain(tables, levels["alert"], month("DEV", "start"), month("CAL", "end"), skip=1)}}
    if run.is_opened():
        r["A"]["TEST, explanation only"] = explain(tables, levels["alert"], month("TEST", "start"), month("TEST", "end"))
    early = {x: t[t["ts_utc"] <= pd.Timestamp(s["CAL"]["end"], tz="UTC") + pd.Timedelta(days=1)] for x, t in tables.items()}
    r["B"] = compare(early, levels["alert"], third, month("CAL", "end"))
    write_json(run.folder(), "monthly.json", r)
    return r


def markdown(r):
    lines = ["# Alerts per month (protocol H7)", "", f"ALERT p <= {r['level']}, {'adaptive' if r['adaptive'] else 'fixed'}. 1.0 = as many ALERT minutes as planned.", "", "## A. Where is the excess?",
             f"| Months | Symbol-months | Days 1 to {START} | Later days | Difference (95% CI) | More at the start? | Too many alerts | ... on the later days alone | ... without the {WORST} worst days |", "|---" * 9 + "|"]
    lines += [f"| {n} | {a['symbol_months']} | {a['first_days']:.2f} | {a['later_days']:.2f} | [{a['difference_ci95'][0]:+.2f}, {a['difference_ci95'][1]:+.2f}] | {'yes' if a['holds'] else 'not shown'} | {a['too_many']} | {a['too_many_by_later_days_alone']} | {a['too_many_without_the_worst_days']} |" for n, a in r["A"].items()]
    lines += ["", "## B. Other references, DEV and CAL", "| Way | Inside 0.7 to 1.3 | Too many | Too few | All months | Episodes per day | Worth a test |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {n} | {b['inside']} of {b['symbol_months']} | {b['too_many']} | {b['too_few']} | {b['all_months']:.2f} | {b['episodes_per_day']:.2f} | {'yes' if b['worth_a_test'] else 'no'} |" for n, b in r["B"].items()]
    return "\n".join(lines)


def cmd_monthly(a):
    print(markdown(measure()))
    return 0

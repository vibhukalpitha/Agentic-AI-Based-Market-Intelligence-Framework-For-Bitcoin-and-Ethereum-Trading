"""Contribution 2 on real alerts: python -m c03 impact dev | test | report (protocol R1).

dev freezes the baseline length; test measures the alerts of TEST once the score was opened there.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from c03.common import config, paths
from c03.common.hashing import sha256_config
from c03.impact import measure, survival
from c03.models.base import read_json, write_json
from c03.scoring import integrity

COLUMNS = ["ts_utc", "has_trades", "close", "volume", "rv_1s"]


def folder():
    return paths.models_dir() / "impact"


def events_file(split):
    return paths.data_dir() / "impact" / f"{split}.parquet"


def settings():
    return sha256_config(config.load("impact"))[:12]


def _read_day(file, columns):
    return pd.read_parquet(file, columns=columns) if file.exists() else None


def read_bars(symbol, first, last):
    """Consecutive minutes from midnight of `first` to the end of `last`; missing days stay empty."""
    root = paths.data_dir() / "barstore_v2" / "bars_1m" / symbol
    days = pd.date_range(first, last).strftime("%Y-%m-%d")
    with ThreadPoolExecutor(8) as pool:                                         # hundreds of small files; Drive answers each one slowly
        parts = [t for t in pool.map(lambda d: _read_day(root / d[:4] / f"{symbol}_{d}.parquet", COLUMNS), days) if t is not None]
    if not parts:
        raise FileNotFoundError(f"no bars of {symbol} from {first} to {last} in {root}")
    minutes = pd.date_range(first, pd.Timestamp(last) + pd.Timedelta(days=1), freq="min", tz="UTC", inclusive="left")
    t = pd.concat(parts).set_index("ts_utc").reindex(minutes)
    t["has_trades"] = t["has_trades"].fillna(False).astype(bool)
    return t.rename_axis("ts_utc").reset_index()


def clean_minutes(symbol, times, first, last):
    """True where a minute has trades and none is missing or doubled."""
    root = paths.data_dir() / "barstore_v2" / "bars_1m" / symbol
    with ThreadPoolExecutor(8) as pool:
        parts = pool.map(lambda d: _read_day(root / d[:4] / f"{symbol}_{d}.parquet", ["ts_utc", "has_trades", "qc_flag"]), pd.date_range(first, last).strftime("%Y-%m-%d"))
        b = pd.concat([t for t in parts if t is not None])
    ok = pd.Series((b["has_trades"].astype(bool) & ~b["qc_flag"].astype(bool)).to_numpy(), index=pd.DatetimeIndex(b["ts_utc"]))
    return ok[~ok.index.duplicated()].reindex(pd.DatetimeIndex(times), fill_value=False).to_numpy()


def read_scores(symbol, first, last, everything=False):
    """Scored minutes of the period. The ALERT level adapts from the first minute of a file, so it is computed on the whole file."""
    levels = integrity.active()["levels"]
    for f in sorted((paths.data_dir() / "scores").glob(f"{symbol}_*.parquet")):
        start, end = f.stem.split("_")[1:]
        if start <= first and end >= last:
            t = pd.read_parquet(f, columns=None if everything else ["ts_utc", "fused", "p"])
            level = integrity.level_path(t["p"].to_numpy(), levels["alert"], levels["adaptive"])
            t["state"] = integrity.states(t["p"], level, level * levels["watch"] / levels["alert"])
            date = pd.DatetimeIndex(t["ts_utc"]).strftime("%Y-%m-%d")
            return t[(date >= first) & (date <= last)].reset_index(drop=True)
    raise FileNotFoundError(f"no scores of {symbol} from {first} to {last}: run `python -m c03 score` first")


def bars_and_state(symbol, first, last):
    """Minutes of one coin with the weeks before them, and the state of every minute."""
    before = (pd.Timestamp(first) - pd.Timedelta(days=config.load("impact")["usual"]["days"])).strftime("%Y-%m-%d")
    bars, scores = read_bars(symbol, before, last), read_scores(symbol, first, last)
    state = pd.Series(scores["state"].to_numpy(), index=pd.DatetimeIndex(scores["ts_utc"])).reindex(pd.DatetimeIndex(bars["ts_utc"])).fillna("NO_DATA").to_numpy(object)
    return bars, state


def series(symbol, first, last):
    bars, state = bars_and_state(symbol, first, last)
    return measure.Series(bars["ts_utc"], measure.indicators(bars), state == "ALERT", state != "NO_DATA")


def split_series(split):
    s = config.load("splits")["splits"][split]
    return {c: series(c, s["start"], s["end"]) for c in config.load("data")["symbols"]}


def found_episodes(s):
    return np.array(integrity.episodes(s.alert, config.load("scoring")["episode_gap_minutes"]), int).reshape(-1, 2)


def table(s, symbol, starts, ends, length, **how):
    rows = pd.DataFrame([s.event(a, b, length, **how) for a, b in zip(starts, ends)])
    rows.insert(0, "symbol", symbol)
    rows.insert(1, "start", s.times[starts])
    rows.insert(2, "end", s.times[ends])
    return rows


def size(rows):
    """Mean log peak of the indicators: one number for the impact of an event."""
    return np.log(rows[[f"peak_{n}" for n in config.load("impact")["indicators"]]]).mean(axis=1, skipna=False).to_numpy()


def dates(rows):
    return pd.DatetimeIndex(rows["start"]).strftime("%Y-%m-%d").to_numpy()


def interval(stat, *by_day, seed=0):
    """95% interval of stat(rows) when whole days are drawn again. `by_day`: the date of every row of every table."""
    rng, days = np.random.default_rng(seed), np.unique(np.concatenate(by_day))
    rows = [pd.Series(np.arange(len(d))).groupby(d).indices for d in by_day]
    out, empty = [], np.empty(0, int)
    for _ in range(config.load("impact")["bootstrap"]):
        drawn = rng.choice(days, len(days))
        out.append(stat(*(np.concatenate([r.get(d, empty) for d in drawn]) for r in rows)))
    return [round(float(v), 3) for v in np.nanpercentile(np.array(out, float), [2.5, 97.5])]


def placebo(all_series, length):
    c, rng, parts = config.load("impact"), np.random.default_rng(config.load("impact")["seed"]), []
    lengths = np.concatenate([np.diff(found_episodes(s), axis=1).ravel() + 1 for s in all_series.values()])
    if not len(lengths):
        raise ValueError("no ALERT in this period")
    for symbol, s in all_series.items():
        parts.append(table(s, symbol, *measure.pseudo_events(rng, s, lengths, c["placebo"]["events"] // len(all_series)), length))
    rows, out = pd.concat(parts, ignore_index=True), {}
    for n in c["indicators"]:
        v = rows[f"level_{n}"].to_numpy()
        out[n] = {"median_level": round(float(np.nanmedian(v)), 3), "ci95": interval(lambda i: np.nanmedian(v[i]) if len(i) else np.nan, dates(rows))}
    low, high = c["placebo"]["within"]
    return {"events": len(rows), "indicators": out, "distance": round(float(np.mean([abs(np.log(x["median_level"])) for x in out.values()])), 4),
            "recovery": survival.summary(rows["minutes"], rows["recovered"], c["recovery"]["horizon_minutes"]),
            "pass": all(low <= x["ci95"][0] and x["ci95"][1] <= high for x in out.values())}


def alerts_and_controls(all_series, length, **how):
    rng, alerts, others = np.random.default_rng(config.load("impact")["seed"]), [], []
    for symbol, s in all_series.items():
        ep = found_episodes(s)
        if not len(ep):
            continue
        a = table(s, symbol, ep[:, 0], ep[:, 1], length, **how)
        a.insert(0, "alert_id", [f"{symbol}-{t:%Y%m%dT%H%M}" for t in a["start"]])
        picks = measure.controls(rng, s, ep[:, 0], ep[:, 1], length)
        starts = np.concatenate(picks)
        long = np.concatenate([np.full(len(p), e - b) for p, (b, e) in zip(picks, ep)]).astype(int)
        o = table(s, symbol, starts, starts + long, length, **how) if len(starts) else a.iloc[:0].drop(columns="alert_id")
        o.insert(0, "alert_id", np.repeat(a["alert_id"].to_numpy(), [len(p) for p in picks]))
        alerts.append(a)
        others.append(o)
    if not alerts:
        raise ValueError("no ALERT in this period")
    return pd.concat(alerts, ignore_index=True), pd.concat(others, ignore_index=True)


def effects(alerts, others):
    """H-R1: log peak of every alert minus the mean log peak of its own controls."""
    out, date = {}, dates(alerts)
    for n in config.load("impact")["indicators"]:
        mean = np.log(others[f"peak_{n}"]).groupby(others["alert_id"]).mean()
        d = np.log(alerts[f"peak_{n}"].to_numpy()) - mean.reindex(alerts["alert_id"]).to_numpy()
        ok = np.isfinite(d)
        d = d[ok]
        ci = interval(lambda i: d[i].mean() if len(i) else np.nan, date[ok]) if ok.any() else [np.nan, np.nan]
        out[n] = {"times_larger": round(float(np.exp(d.mean())), 2) if ok.any() else None, "log_difference": round(float(d.mean()), 3) if ok.any() else None, "ci95": ci, "n": int(ok.sum()), "pass": bool(ci[0] > 0)}
    return {"indicators": out, "pass": all(x["pass"] for x in out.values())}


def censoring(alerts):
    """H-R3: Kaplan-Meier median minus the median of the cases that did recover."""
    horizon, m, r = config.load("impact")["recovery"]["horizon_minutes"], alerts["minutes"].to_numpy(float), alerts["recovered"].to_numpy(bool)

    def gap(i):
        s = survival.summary(m[i], r[i], horizon)
        if s["median_of_the_uncensored"] is None:
            return np.nan
        return (horizon if s["median_recovery_minutes"] is None else s["median_recovery_minutes"]) - s["median_of_the_uncensored"]
    ci = interval(gap, dates(alerts))
    return {"gap_minutes": round(float(gap(np.arange(len(m)))), 1), "ci95": ci, "pass": bool(ci[0] > 0)}


def evaluate(split, all_series, length):
    from c03.impact import links
    c = config.load("impact")
    horizon = c["recovery"]["horizon_minutes"]
    alerts, others = alerts_and_controls(all_series, length)
    alerts = alerts.sort_values(["start", "symbol"], ignore_index=True)
    alerts["size"], alerts["level"] = size(alerts), None
    for _, g in alerts.groupby("symbol"):
        alerts.loc[g.index, "level"] = np.array(measure.impact_levels(g["size"]), object)
    alerts = links.add_evidence(alerts, split)
    out = {"split": split, "settings": settings(), "baseline_minutes": length, "alerts": len(alerts), "with_controls": int(alerts["alert_id"].isin(others["alert_id"]).sum()),
           "V5": placebo(all_series, length), "H-R1": effects(alerts, others), "H-R2": links.with_evidence(alerts), "H-R3": censoring(alerts), "H-R4": links.with_book(split, length) if split == "TEST" else None,
           "recovery": {"alerts": survival.summary(alerts["minutes"], alerts["recovered"], horizon), "controls": survival.summary(others["minutes"], others["recovered"], horizon),
                        **{n: survival.summary(alerts[f"minutes_{n}"], alerts[f"recovered_{n}"], horizon) for n in c["indicators"]}},
           "by_impact_level": {n: survival.summary(g["minutes"], g["recovered"], horizon) for n in ("low", "medium", "high") if len(g := alerts[alerts["level"] == n])},
           "curves": {n: [round(float(v), 4) for v in survival.curve(t["minutes"], t["recovered"], horizon)] for n, t in (("alerts", alerts), ("controls", others))}, "sensitivity": {}}
    for t in sorted({c["recovery"]["tolerance"], *c["sensitivity"]["tolerance"]}):
        for k in sorted({c["recovery"]["k_minutes"], *c["sensitivity"]["k_minutes"]}):
            a = pd.concat([table(s, n, *found_episodes(s).T, length, tolerance=t, k=k) for n, s in all_series.items() if s.alert.any()])
            r = survival.summary(a["minutes"], a["recovered"], horizon)
            out["sensitivity"][f"{t:.0%}, {k} min"] = {"median": r["median_recovery_minutes"], "within_60": r["share_recovered"].get("60"), "censored": r["share_censored"]}
    file = events_file(split)
    file.parent.mkdir(parents=True, exist_ok=True)
    alerts.to_parquet(file, index=False)
    return out


def markdown(r):
    lines = [f"### {r['split']}: {r['alerts']} alerts, baseline of {r['baseline_minutes']} minutes, settings {r['settings']}", "",
             "| indicator | placebo level (95%) | alerts against controls (95%, log) | larger by |", "|---|---|---|---|"]
    for n, p in r["V5"]["indicators"].items():
        e = r["H-R1"]["indicators"][n]
        lines.append(f"| {n} | {p['median_level']} ({p['ci95'][0]} to {p['ci95'][1]}) | {e['log_difference']} ({e['ci95'][0]} to {e['ci95'][1]}) | {e['times_larger']} times |")
    lines += ["", "| back to usual | median minutes | within 15 | 30 | 60 | censored |", "|---|---|---|---|---|---|"]
    for n, s in r["recovery"].items():
        share = s["share_recovered"]
        lines.append(f"| {n} | {s['median_recovery_minutes']} | {share.get('15')} | {share.get('30')} | {share.get('60')} | {s['share_censored']} |")
    rows = [(f"impact {n}", s) for n, s in r["by_impact_level"].items()] + [(f"evidence {n}", v["recovery"]) for n, v in r["H-R2"]["by_level"].items()]
    lines += ["", "| alerts by | number | median minutes | within 60 | censored |", "|---|---|---|---|---|", *(f"| {n} | {s['n']} | {s['median_recovery_minutes']} | {s['share_recovered'].get('60')} | {s['share_censored']} |" for n, s in rows)]
    lines += ["", "| evidence level | alerts | median length, minutes | peak, times the usual |", "|---|---|---|---|", *(f"| {n} | {v['alerts']} | {v['median_length']:.0f} | {v['times_usual']} |" for n, v in r["H-R2"]["by_level"].items())]
    lines += ["", "| definition | median minutes | within 60 | censored |", "|---|---|---|---|", *(f"| {n} | {s['median']} | {s['within_60']} | {s['censored']} |" for n, s in r["sensitivity"].items()), ""]
    book, e = r["H-R4"], r["H-R2"]
    if book and book["alerts"]:
        lines += [f"Order-book days: {book['days']} coin-days, {book['alerts']} alerts, {book['quiet_moments']} quiet moments of the same days (H-R4, only described)", "",
                  "| indicator | peak, alerts | peak, quiet | back to usual, alerts (median minutes) | quiet | censored, alerts |", "|---|---|---|---|---|---|"]
        for n, v in book["indicators"].items():
            a, q = v["alerts"], v.get("quiet", {})
            lines.append(f"| {n} | {a['peak']} | {q.get('peak')} | {a['median_recovery_minutes']} | {q.get('median_recovery_minutes')} | {a['share_censored']} |")
        lines.append("")
    lines += [f"- V5 {'passed' if r['V5']['pass'] else 'FAILED'}", f"- H-R1 {'passed' if r['H-R1']['pass'] else 'FAILED'}",
              f"- H-R2 {'passed' if e['pass'] else 'FAILED'}: rank correlation of evidence level and peak {e['peak']['rank_correlation']} ({e['peak']['ci95'][0]} to {e['peak']['ci95'][1]}); with the mean during the alert {e['mean']['rank_correlation']} ({e['mean']['ci95'][0]} to {e['mean']['ci95'][1]})",
              f"- H-R3 {'passed' if r['H-R3']['pass'] else 'FAILED'}: gap {r['H-R3']['gap_minutes']} minutes ({r['H-R3']['ci95'][0]} to {r['H-R3']['ci95'][1]})"]
    return "\n".join(lines) + "\n"


def cmd_dev(_):
    if (folder() / "frozen.json").exists() and read_json(folder(), "frozen.json")["settings"] != settings():
        raise ValueError("the impact settings changed after they were frozen on DEV")
    data = split_series("DEV")
    table_of = {str(n): placebo(data, n) for n in config.load("impact")["baseline"]["length_minutes_candidates"]}
    length = int(min(table_of, key=lambda n: table_of[n]["distance"]))
    write_json(folder(), "frozen.json", {"protocol": "R1", "settings": settings(), "baseline_minutes": length, "candidates": table_of})
    write_json(folder(), "result_dev.json", evaluate("DEV", data, length))
    return cmd_report(_)


def cmd_test(_):
    if not (folder() / "frozen.json").exists():
        raise ValueError("run `python -m c03 impact dev` first")
    frozen = read_json(folder(), "frozen.json")
    if frozen["settings"] != settings():
        raise ValueError("the impact settings changed after they were frozen on DEV")
    if not (integrity.folder() / "result_test.json").exists():
        raise ValueError("the score was not opened on TEST yet: TEST stays closed")
    if not (folder() / "result_test.json").exists():
        write_json(folder(), "result_test.json", evaluate("TEST", split_series("TEST"), frozen["baseline_minutes"]))
    return cmd_report(_)


def cmd_report(_):
    found = [read_json(folder(), f"result_{s}.json") for s in ("dev", "test") if (folder() / f"result_{s}.json").exists()]
    if not found:
        raise FileNotFoundError("no impact result yet: run `python -m c03 impact dev`")
    print("\n".join(markdown(r) for r in found))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="c03 impact")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn, text in (("dev", cmd_dev, "fix the baseline length and measure the alerts of DEV"), ("test", cmd_test, "measure the alerts of TEST"), ("report", cmd_report, "show the stored results")):
        sub.add_parser(name, help=text).set_defaults(fn=fn)
    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except ValueError as e:
        print(f"error: {e}")
        return 1

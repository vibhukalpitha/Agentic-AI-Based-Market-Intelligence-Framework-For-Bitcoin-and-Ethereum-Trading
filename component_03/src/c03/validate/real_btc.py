"""Documented false news on real BTC and the minutes of official news (protocol B1): python -m c03 realbtc train | measure | report.

  train    the chosen score again, every month with nothing but the data before it (GPU); finished models are kept
  measure  the four cases, their impact and recovery, and the news minutes; once
  report   the stored result
The models made here never become a released version.
"""
import argparse
import logging
import shutil
import time

import numpy as np
import pandas as pd

from c03.common import config, paths
from c03.common import logging as c03_logging
from c03.common.hashing import sha256_config
from c03.common.versions import libraries
from c03.engine import bundle, registry, retrain
from c03.engine.evidence import past_scores
from c03.engine.scorer import Scorer
from c03.explain import shapley
from c03.features.trade_features import feature_names
from c03.impact import measure as impact
from c03.impact import run as impact_run
from c03.models import evaluate, refresh, relations, scan, torch_tools, train, unseen
from c03.models.base import read_json, write_json
from c03.pattern import namer as naming
from c03.pattern import study
from c03.scoring import integrity

log = logging.getLogger("c03.validate")
LOOK_BACK = 200
MINUTE = pd.Timedelta(minutes=1)


def cfg():
    return config.load("real_btc")


def folder():
    return paths.models_dir() / "real_btc"


def stamp(live):
    """What the result depends on: the settings of the cases, of the training and the design of the released version."""
    return {"settings": sha256_config(cfg())[:12], "training": refresh.settings()[:12], "design_of": live.about["version"], "levels": integrity.active()["levels"]}


def at(text):
    return pd.Timestamp(text, tz="UTC")


# ------------------------------------------------------------------ training without the future
def months():
    c, every = cfg(), config.load("refresh")["every"]
    return pd.date_range(str(c["first_month"]), str(c["last_month"]), freq="MS" if every == "month" else f"{every}D").strftime("%Y-%m-%d").tolist()


def cut(data, month):
    """Only what lies before the month counts as TRAIN, minutes and planted days alike."""
    i = data.info
    if "split_before" not in i:
        i["split_before"] = i["split"]
    i["split"] = np.where((i["date"] < month).to_numpy(), i["split_before"], "LATER")
    return data


def start_new(data, run, name, seed, window):
    """One detector without any refresh."""
    if name == "sequence_transformer":
        pools, label, weight = unseen.stretches(data)
        return unseen.SequenceTransformer().fit_sequences(np.nan_to_num(data.x), pools, label, weight, seed)
    m = relations.CLASSES[name]()
    return m.fit_sequences(np.nan_to_num(data.x), relations.normal_rows(data, m.minutes, 1_000_000, seed), seed)


def train_all():
    live, c, todo = registry.current(), cfg(), []
    wanted, mark = {x["model"] for x in c["cases"].values() if x["model"]}, stamp(live)
    place = lambda month, name, k: folder() / "models" / month / f"{name}_s{k}"
    done = lambda f: (f / "manifest.json").exists() and read_json(f, "manifest.json")["training"] == mark["training"]
    names = live.about["detectors"]
    for month in ["start", *months()]:
        for name, seeds in names.items():
            if name in refresh.GO_ON or month in wanted:
                todo += [(month, name, k) for k in range(len(seeds)) if not done(place(month, name, k))]
    if not todo and all((folder() / "versions" / m / "manifest.json").exists() for m in wanted):
        return
    data, result = train.load_data(), read_json(train.round_folder(), "result_M1.json")
    window, t0, n = result["window_minutes"], time.time(), 0
    for month in ["start", *months()]:
        first = months()[0] if month == "start" else month
        jobs = [(name, k) for m, name, k in todo if m == month]
        if not jobs and not (month in wanted and not (folder() / "versions" / month / "manifest.json").exists()):
            continue
        run, known = train.Run(cut(data, first), train.round_folder(), result["arm"]), {}
        recent = None if month == "start" else refresh.Recent(month)
        log.info("%s: %d planted days are known", month, len(run.train_days))
        for name, k in jobs:
            f, rng, t1 = place(month, name, k), np.random.default_rng([k, int(first.replace("-", "")), 41]), time.time()
            if f.exists():
                shutil.rmtree(f)
            if month == "start":
                m = start_new(data, run, name, k, window)
            elif name == "scan":
                m = scan.fit(data, month, recent)
            elif name in refresh.GO_ON:
                i = months().index(month)
                m = refresh.go_on(data, recent, name, k, month, None, place(months()[i - 1] if i else "start", name, k), rng, known)
            elif name == "comovement":
                m = refresh.fit_comovement(data, recent, rng)
            else:
                m = refresh.fit_windows(run, recent, name, k, window, None, rng)
            m.save(f)
            write_json(f, "manifest.json", {"detector": name, "seed": k, "month": month, "training": mark["training"], "seconds": round(time.time() - t1, 1)})
            n += 1
            log.info("trained %s for %s on %s in %.0f s (%d of %d)", f.name, month, torch_tools.device(), time.time() - t1, n, len(todo))
        if month in wanted:
            home = folder() / "versions"
            if (home / month).exists():
                shutil.rmtree(home / month)
            places = {name: [place(month, name, k) for k in range(len(seeds))] for name, seeds in names.items()}
            models = {name: [refresh.load_class(name, p) if name != "scan" else scan.Scan.load(p) for p in ps] for name, ps in places.items()}
            until = f"{pd.Timestamp(month) - pd.Timedelta(days=1):%Y-%m-%d}"
            bundle.write(month, places, *retrain.ranks_of(live, models, data, recent, month), live.levels, until, "only for protocol B1, never released", window, home)
            log.info("the score of %s is ready, trained until %s", month, until)


# ------------------------------------------------------------------ scores
def price_rule(symbol, times):
    """p-value of the size of the price move alone against its own past week."""
    week = pd.Timedelta(days=config.load("scoring")["reference_days"])
    t = pd.read_parquet(paths.data_dir() / "features" / f"{symbol}.parquet", columns=["ts_utc", "ret_1m"], filters=[("ts_utc", ">=", times.iloc[0] - week), ("ts_utc", "<=", times.iloc[-1])]).set_index("ts_utc")["ret_1m"].abs()
    return pd.Series(integrity.p_values(t.to_numpy()), index=t.index).reindex(pd.DatetimeIndex(times)).to_numpy()


def month_scores(symbol, case):
    """Every minute of the month of a case: time, p-value, ALERT level, p-value of the price rule."""
    first = at(case["report"]).normalize().replace(day=1)
    end, lv = first + pd.DateOffset(months=1), integrity.active()["levels"]
    if case["model"] is None:
        t = past_scores(symbol)
        t = t[(t["ts_utc"] >= first) & (t["ts_utc"] < end)].reset_index(drop=True)
    else:
        scorer, week = Scorer(folder() / "versions" / case["model"]), pd.Timedelta(days=config.load("scoring")["reference_days"])
        x = pd.read_parquet(paths.data_dir() / "features" / f"{symbol}.parquet", columns=["ts_utc", *feature_names()], filters=[("ts_utc", ">=", first - week - LOOK_BACK * MINUTE), ("ts_utc", "<", end)])
        values = x[feature_names()].to_numpy(np.float32)
        kept = folder() / "scores" / f"{symbol}_{case['model']}_{scorer.about['created'].replace(':', '')}.npz"
        if not kept.exists():
            kept.parent.mkdir(parents=True, exist_ok=True)
            np.savez(kept, **scorer.table(values, first=LOOK_BACK))
            log.info("scored %s in the month of %s", symbol, case["report"][:10])
        with np.load(kept) as f:
            fused = f["fused"]
        t = pd.DataFrame({"ts_utc": x["ts_utc"].to_numpy()[LOOK_BACK:], "fused": fused})
        t["ts_utc"] = pd.to_datetime(t["ts_utc"], utc=True)
        t["p"] = integrity.p_values(t["fused"])
        t["alert"] = integrity.level_path(t["p"].to_numpy(), lv["alert"], lv["adaptive"])
        t = t[t["ts_utc"] >= first].reset_index(drop=True)
    t["price_p"] = price_rule(symbol, t["ts_utc"])
    return t


def starts_of(p, level):
    """Position of the first minute of every ALERT episode."""
    return np.array([a for a, _ in integrity.episodes(np.asarray(p) <= np.asarray(level), config.load("scoring")["episode_gap_minutes"])], int)


def window_of(case):
    """(first minute, last minute), both inside."""
    return at(case["report"]), at(case["correction"]) + cfg()["after_correction_minutes"] * MINUTE


def in_window(t, starts, first, length):
    """Does an episode start in the `length` minutes from `first` on?"""
    k = int(np.searchsorted(t["ts_utc"], first))
    return bool(((starts >= k) & (starts < k + length)).any())


def chance_of(t, starts, skip, length):
    """Share of the windows of other days of the month (from its 2nd day) in which an episode starts."""
    hits = []
    for day in pd.date_range(t["ts_utc"].iloc[0].normalize() + pd.Timedelta(days=1), t["ts_utc"].iloc[-1].normalize()):
        if day != skip:
            hits += [in_window(t, starts, day + k * length * MINUTE, length) for k in range(1440 // length)]
    return float(np.mean(hits)), len(hits)


def at_least(k, chances):
    """Probability of k or more hits when every case has its own chance."""
    p = np.array([1.0])
    for c in chances:
        p = np.convolve(p, [1 - c, c])
    return float(p[k:].sum())


def name_and_signals(case, window, minute):
    """What the system would show at one minute, with a namer that was trained on nothing later."""
    alpha = study.frozen()["alpha"]
    if case["model"]:
        w, t = study.training_table()
        early = (t["date"] < case["model"]).to_numpy()
        namer = study.fit(w[early], t[early].reset_index(drop=True))
    else:
        namer = naming.Namer.load(study.folder() / study.frozen()["settings"])
    name = "no names released" if alpha is None else naming.label(namer.name(naming.describe(window[None, -study.STRETCH:], np.array([minute])), alpha)[0])
    return name, shapley.explain(Scorer(folder() / "versions" / case["model"]), window) if case["model"] else None


def features_before(symbol, minute, n):
    """The stretch of n minutes that ends at one minute."""
    t = pd.read_parquet(paths.data_dir() / "features" / f"{symbol}.parquet", columns=["ts_utc", *feature_names()], filters=[("ts_utc", ">", minute - n * MINUTE), ("ts_utc", "<=", minute)])
    return t[feature_names()].to_numpy(np.float32)


# ------------------------------------------------------------------ impact and recovery
def disturbance(symbol, t, first, last, alert_at):
    """Protocol R1 for the fixed window and for the ALERT that started in it, each beside quiet moments of the month."""
    length, month = read_json(impact_run.folder(), "frozen.json")["baseline_minutes"], t["ts_utc"].iloc[0]
    before = month - pd.Timedelta(days=config.load("impact")["usual"]["days"])
    bars = impact_run.read_bars(symbol, f"{before:%Y-%m-%d}", f"{t['ts_utc'].iloc[-1]:%Y-%m-%d}")
    p = pd.Series(t["p"].to_numpy(), index=pd.DatetimeIndex(t["ts_utc"])).reindex(pd.DatetimeIndex(bars["ts_utc"])).to_numpy()
    level = pd.Series(t["alert"].to_numpy(), index=pd.DatetimeIndex(t["ts_utc"])).reindex(pd.DatetimeIndex(bars["ts_utc"])).to_numpy()
    x, alert = impact.indicators(bars), np.nan_to_num(p, nan=1.0) <= np.nan_to_num(level, nan=-1.0)
    real, plain = impact.Series(bars["ts_utc"], x, alert, ~np.isnan(p)), impact.Series(bars["ts_utc"], x, np.zeros(len(x), bool))
    where = lambda m: int(np.searchsorted(real.times, m))
    events = {"window": (plain, where(first), where(last))}
    if alert_at is not None:
        ep = next((a, b) for a, b in integrity.episodes(alert, config.load("scoring")["episode_gap_minutes"]) if a == where(alert_at))
        events["alert"] = (real, *ep)
    out = {}
    for n, (s, a, b) in events.items():
        picks = impact.controls(np.random.default_rng(config.load("impact")["seed"]), real, [a], [b], length)[0]
        show = lambda e: {**{f"peak_{k}": round(float(e[f"peak_{k}"]), 2) for k in config.load("impact")["indicators"]}, "minutes": None if np.isnan(e["minutes"]) else int(e["minutes"]), "recovered": bool(e["recovered"])}
        quiet = pd.DataFrame([s.event(int(q), int(q) + b - a, length) for q in picks])
        out[n] = {"first": f"{real.times[a]:%H:%M}", "last": f"{real.times[b]:%H:%M}", **show(s.event(a, b, length)), "quiet_moments": len(quiet),
                  "quiet": {k: round(float(quiet[k].median()), 2) for k in [*(f"peak_{i}" for i in config.load("impact")["indicators"]), "minutes"]} if len(quiet) else None}
    close = bars.set_index("ts_utc")["close"]
    part = close[first - MINUTE:last]
    out["price"] = {"before": round(float(part.iloc[0]), 2), "highest": round(float(part.max()), 2), "lowest": round(float(part.min()), 2), "at_the_end": round(float(part.iloc[-1]), 2)}
    return out


# ------------------------------------------------------------------ the two parts
def one_case(key, case):
    main, (first, last) = cfg()["symbol"], window_of(case)
    length, out = int((last - first) / MINUTE) + 1, {"title": case["title"], "first": str(first), "last": str(last), "minutes": 0, "coins": {}}
    out["minutes"] = length
    for symbol in config.load("data")["symbols"]:
        t = month_scores(symbol, case)
        k, r = int(np.searchsorted(t["ts_utc"], first)), {}
        for rule, p in (("score", t["p"]), ("price_only", t["price_p"])):
            starts, part = starts_of(p, t["alert"]), p.iloc[k:k + length].to_numpy()
            inside = starts[(starts >= k) & (starts < k + length)]
            chance, n = chance_of(t, starts, first.normalize(), length)
            r[rule] = {"alert": bool(len(inside)), "first_alert": str(t["ts_utc"].iloc[inside[0]]) if len(inside) else None, "already_on": bool((p <= t["alert"]).iloc[max(k - 1, 0)]),
                       "smallest_p": round(float(np.nanmin(part)), 6) if np.isfinite(part).any() else None, "chance": round(chance, 4), "windows": n, "episodes_per_day": round(len(starts) / (len(t) / 1440), 2)}
        out["coins"][symbol] = r
        if symbol == main and r["score"]["smallest_p"] is not None:
            asked = t["ts_utc"].iloc[k + int(np.nanargmin(t["p"].iloc[k:k + length]))]
            name, why = name_and_signals(case, features_before(symbol, asked, study.STRETCH), int(asked.timestamp() // 60))
            out |= {"asked_minute": str(asked), "name": name, "signals": why, "impact": disturbance(symbol, t, first, last, at(r["score"]["first_alert"][:16]) if r["score"]["alert"] else None)}
    log.info("case %s is measured", key)
    return out


def news_moments():
    """Every listed release as (kind, UTC time)."""
    c = cfg()["news"]
    return [(k, pd.Timestamp(f"{d} {c[k]['clock']}", tz="America/New_York").tz_convert("UTC")) for k in ("cpi", "fomc") for d in map(str, c[k]["dates"]) if str(c["first"]) <= d <= str(c["last"])]


def news(length, main_p):
    c, moments, rows = cfg()["news"], news_moments(), []
    times = {m for _, m in moments}
    for symbol in config.load("data")["symbols"]:
        t = past_scores(symbol)
        t["price_p"] = price_rule(symbol, t["ts_utc"])
        for rule, p in (("score", t["p"]), ("price_only", t["price_p"])):
            starts = starts_of(p, t["alert"])
            for kind, m in moments:
                k = int(np.searchsorted(t["ts_utc"], m))
                part = p.iloc[k:k + length].to_numpy()
                if len(part) < length or t["ts_utc"].iloc[k] != m or not np.isfinite(part).any():
                    continue
                local = m.tz_convert("America/New_York").tz_localize(None)                                     # the same clock time in New York, also when the clocks change
                others = [(local + pd.Timedelta(days=d)).tz_localize("America/New_York").tz_convert("UTC") for d in c["other_days"]]
                others = [o for o in others if o not in times and t["ts_utc"].iloc[0] <= o <= t["ts_utc"].iloc[-1] - length * MINUTE]
                rows.append({"symbol": symbol, "rule": rule, "kind": kind, "date": f"{m:%Y-%m-%d}", "alert": float(in_window(t, starts, m, length)), "chance": float(np.mean([in_window(t, starts, o, length) for o in others])) if others else np.nan, "p": float(np.nanmin(part))})
    t, out = pd.DataFrame(rows).dropna(subset=["chance"]), {}
    boot = config.load("models")["evaluation"]["bootstrap"]
    for (rule, symbol), g in [*t.groupby(["rule", "symbol"]), *(((r, "both"), g) for r, g in t.groupby("rule"))]:
        d = (g["alert"] - g["chance"]).to_numpy()
        out[f"{rule}, {symbol}"] = {"moments": len(g), "alert": round(float(g["alert"].mean()), 3), "chance": round(float(g["chance"].mean()), 3), "difference": round(float(d.mean()), 3), "ci95": evaluate.bootstrap_days(d, g["date"].to_numpy(), boot),
                                    "by_kind": {k: round(float(x["alert"].mean()), 3) for k, x in g.groupby("kind")}}
    mine = t[(t["rule"] == "score") & (t["symbol"] == cfg()["symbol"])]
    return {"table": out, "raises_alerts": out["score, both"]["ci95"][0] > 0, "more_unusual_than_the_main_case": None if main_p is None else round(float((mine["p"] < main_p).mean()), 3), "moments": len(mine)}


def measure():
    live = registry.current()
    mark = stamp(live)
    if (folder() / "result.json").exists():
        r = read_json(folder(), "result.json")
        if {k: r[k] for k in mark} != mark:
            raise ValueError("the cases were measured with other settings: nothing can be changed any more")
        return r
    c = cfg()
    missing = [x["model"] for x in c["cases"].values() if x["model"] and not (folder() / "versions" / x["model"] / "manifest.json").exists()]
    if missing:
        raise ValueError(f"models for {missing[0]} are missing: run `python -m c03 realbtc train` first")
    cases, s = {k: one_case(k, x) for k, x in c["cases"].items()}, c["symbol"]
    main, hits = cases[c["main_case"]], [x["coins"][s]["score"]["alert"] for x in cases.values()]
    chance = at_least(sum(hits), [x["coins"][s]["score"]["chance"] for x in cases.values()])
    price = [x["coins"][s]["price_only"] for x in cases.values()]
    r = {**mark, "libraries": libraries(), "cases": cases, "H-B1": {"pass": main["coins"][s]["score"]["alert"]},
         "H-B2": {"found": int(sum(hits)), "of": len(hits), "by_chance": round(chance, 5), "pass": bool(chance < c["max_chance"])},
         "price_only": {"found": int(sum(x["alert"] for x in price)), "by_chance": round(at_least(sum(x["alert"] for x in price), [x["chance"] for x in price]), 5)},
         "news": news(main["minutes"], main["coins"][s]["score"]["smallest_p"])}
    write_json(folder(), "result.json", r)
    return r


def markdown(r):
    s, word, lines = cfg()["symbol"], lambda h: "passed" if h["pass"] else "**FAILED**", []
    lines += [f"# Documented false news on BTC and official news (protocol B1, settings {r['settings']}, design of version {r['design_of']})", "", f"- H-B1 {word(r['H-B1'])}: {r['cases'][cfg()['main_case']]['title']}",
              f"- H-B2 {word(r['H-B2'])}: {r['H-B2']['found']} of {r['H-B2']['of']} cases get an ALERT; as many or more by chance: {r['H-B2']['by_chance']}", f"- price move alone, same level: {r['price_only']['found']} of {r['H-B2']['of']}, by chance {r['price_only']['by_chance']}", "",
              "| Case | Coin, rule | ALERT starts in the window | First minute | Smallest p | Chance | Episodes a day in that month |", "|---|---|---|---|---|---|---|"]
    for x in r["cases"].values():
        for coin, rules in x["coins"].items():
            for rule, v in rules.items():
                lines.append(f"| {x['title']}, {x['first'][:16]} + {x['minutes']} min | {coin}, {rule} | {'**yes**' if v['alert'] else 'no, was already on' if v['already_on'] else 'no'} | {(v['first_alert'] or '-')[11:16] or '-'} | {v['smallest_p']} | {v['chance']:.3f} of {v['windows']} | {v['episodes_per_day']} |")
    lines += ["", f"## Impact and recovery, {s} (protocol R1; 1 = usual)", "", "| Case | What | Peak volatility | Peak volume | Peak price move | Back to usual after the end, minutes | Quiet moments: the same, median |", "|---|---|---|---|---|---|---|"]
    back = lambda v: "-" if v["minutes"] is None else str(v["minutes"]) if v["recovered"] else f"not seen, watched {v['minutes']}"
    for x in r["cases"].values():
        for n in ("window", "alert"):
            v = x.get("impact", {}).get(n)
            if v:
                q = v["quiet"]
                lines.append(f"| {x['title']} | {'report to correction' if n == 'window' else 'ALERT'} {v['first']} to {v['last']} | {v['peak_volatility']} | {v['peak_volume']} | {v['peak_price_move']} | {back(v)} | "
                             + (f"{q['peak_volatility']}, {q['peak_volume']}, {q['peak_price_move']}, {q['minutes']:.0f} min ({v['quiet_moments']})" if q else "none") + " |")
    for x in r["cases"].values():
        if "name" in x:
            why = "" if not x["signals"] else "; signals: " + ", ".join(f"{g['label']} {g['share']:.0%}" for g in x["signals"]["groups"])
            lines.append(f"\n{x['title']}: price before {x['impact']['price']['before']}, highest {x['impact']['price']['highest']}, lowest {x['impact']['price']['lowest']}, at the end {x['impact']['price']['at_the_end']}. Most unusual minute {x['asked_minute'][11:16]}, looks like: {x['name']}{why}")
    n = r["news"]
    lines += ["", "## Official news (US inflation and interest rates), no verdict", "", "| Rule, coin | Moments | ALERT starts | Chance, same clock time on other days | Difference (95%) | Inflation | Interest rate |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {k} | {v['moments']} | {v['alert']:.3f} | {v['chance']:.3f} | {v['difference']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {v['by_kind'].get('cpi', float('nan')):.3f} | {v['by_kind'].get('fomc', float('nan')):.3f} |" for k, v in n["table"].items()]
    lines += ["", "Official news raises alerts too; an alert alone does not separate manipulation from news, a person has to look at the calendar." if n["raises_alerts"] else "Official news raises no more alerts than other moments.",
              f"{n['more_unusual_than_the_main_case']} of the {n['moments']} news moments of {s} were more unusual than the case of H-B1 (smaller p-value)."]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="c03 realbtc", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "measure", "report"])
    a = ap.parse_args(argv)
    c03_logging.setup()
    try:
        if a.cmd == "train":
            train_all()
            print("READY: the models that never saw these days are trained. Nothing was scored yet.")
            return 0
        if a.cmd == "report" and not (folder() / "result.json").exists():
            raise ValueError("no result yet: run `python -m c03 realbtc measure`")
        print(markdown(measure()))
    except ValueError as e:
        print(f"error: {e}")
        return 1
    return 0

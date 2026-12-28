"""Compare the order-book detectors on TUNE, freeze one, open TEST once (protocol L2, section 4)."""
import datetime as dt
import logging
import time
import zipfile

import numpy as np
import pandas as pd

from c03.common import config, paths
from c03.common.hashing import sha256_config
from c03.common.versions import libraries
from c03.models import evaluate
from c03.models.base import read_json, write_json
from c03.orderbook import build, detector
from c03.orderbook.features import RULES
from c03.orderbook.plant import DAY, PATTERNS, plant_day
from c03.scoring.fusion import Fusion, TailRank

log = logging.getLogger("c03.orderbook")


def folder():
    return detector.place()


def settings():
    c = detector.cfg()
    return sha256_config({"detector": detector.settings(), "evaluation": c["evaluation"], "candidates": c["candidates"]})


class Days:
    """Scores of all good days of one split, without and with planted events. Finished days are kept."""

    def __init__(self, split):
        self.keys, self.clean, planted, events, planted_b, events_b = build.good_days(split), [], [], [], [], []
        place, models = folder() / f"scores_{split.lower()}", None
        place.mkdir(parents=True, exist_ok=True)
        t0, new = time.time(), 0
        for k, (symbol, date) in enumerate(self.keys, 1):
            file, table = place / f"{symbol}_{date}_{detector.settings()[:12]}.npz", pd.read_parquet(build.file_of(symbol, date))
            changed, e = plant_day(table, symbol, date)
            events.append(e)
            other = plant_day(table, symbol, date, copy=201, version="B") if detector.cfg()["repair"] else None
            if other:
                events_b.append(other[1])
            if not file.exists():
                shared = {}                                                              # an arm takes XGBoost, scan and rules from the stored scores of round 2
                stored = detector.place(of_round=True) / place.name / f"{symbol}_{date}_{detector.settings(of_round=True)[:12]}.npz"
                if detector.arm() and stored.exists():
                    with np.load(stored) as f:
                        shared = {v: {n[len(v) + 1:]: f[n] for n in f.files if n.startswith(v + "/")} for v in ("clean", "planted", "other")}
                models = models or {p: detector.Models(p) for p in (None, *PATTERNS)}
                scores = {f"{v}/{n}": s for v, t in (("clean", table), ("planted", changed)) for n, s in detector.score_table(models, t, shared.get(v)).items()}
                if other:
                    scores |= {f"other/{n}": s for n, s in detector.score_table({None: models[None]}, other[0], shared.get("other")).items()}
                part = file.with_suffix(".part")
                with open(part, "wb") as f:
                    np.savez(f, **scores)
                part.replace(file)
                new += 1
                log.info("scored %d of %d %s days, about %.0f minutes left", k, len(self.keys), split, (time.time() - t0) / new * (len(self.keys) - k) / 60)
            with np.load(file) as f:
                self.clean.append({n[6:]: f[n] for n in f.files if n.startswith("clean/")})
                planted.append({n[8:]: f[n] for n in f.files if n.startswith("planted/")})
                planted_b.append({n[6:]: f[n] for n in f.files if n.startswith("other/")})
        self.planted = dict(zip(self.keys, planted))
        self.events = pd.concat(events, ignore_index=True)
        self.planted_b, self.events_b = dict(zip(self.keys, planted_b)), pd.concat(events_b, ignore_index=True) if events_b else None

    def normal(self, value):
        """value({name: scores}) of all untouched days: (scores, position of each second). Days never touch each other."""
        parts = [value(d) for d in self.clean]
        s, at = np.concatenate(parts), np.concatenate([k * 10 * DAY + np.arange(DAY) for k in range(len(parts))])
        ok = ~np.isnan(s)
        return s[ok], at[ok]

    def limit(self, value, per_day=None):
        e = detector.cfg()["evaluation"]
        return evaluate.threshold(*self.normal(value), len(self.keys), per_day or e["budget_per_day"], e["episode_gap_seconds"])

    def found(self, value, limit, rows=slice(None)):
        e = self.events[rows].rename(columns={"start": "start_minute", "end": "end_minute"})        # here the unit is the second
        return evaluate.detected(e, {k: value(d) for k, d in self.planted.items()}, limit, detector.cfg()["evaluation"]["grace_seconds"])

    def found_b(self, value, limit):
        e = self.events_b.rename(columns={"start": "start_minute", "end": "end_minute"})
        return evaluate.detected(e, {k: value(d) for k, d in self.planted_b.items()}, limit, detector.cfg()["evaluation"]["grace_seconds"])[0]

    def recall(self, value, per_day=None, rows=slice(None)):
        return self.found(value, self.limit(value, per_day), rows)

    def false_alerts(self, value, limit):
        s, at = self.normal(value)
        return evaluate.episodes(at[s > limit], detector.cfg()["evaluation"]["episode_gap_seconds"]) / len(self.keys)


def single(name):
    return lambda d: d[name]


def ranked(frozen, name, left_out=None):
    """The fused score of one candidate as a function of the detector scores of a day."""
    f, rank = frozen["fusions"][left_out or "all"][name], {n: TailRank(**r) for n, r in frozen["rank"].items()}
    fusion, key = Fusion.from_dict(f), lambda n: n if not left_out or n == "scan" else f"{n}|{left_out}"
    return lambda d: fusion({n: rank[key(n)](d[key(n)]) for n in fusion.inputs})


def describe(days, found, delay):
    e = days.events
    by = lambda g: {str(k): round(float(found[i].mean()), 3) for k, i in e.groupby(g, observed=True).indices.items()}
    third = lambda c: pd.concat([pd.qcut(g[c].rank(method="first"), 3, labels=["low", "middle", "high"]) for _, g in e.groupby("pattern")]).reindex(e.index)
    return {"recall": round(float(found.mean()), 3), "ci95": evaluate.bootstrap_days(found, e["date"], detector.cfg()["evaluation"]["bootstrap"]), "by_pattern": by("pattern"), "by_symbol": by("symbol"),
            "by_size": by([e["pattern"], third("size")]), "by_seconds": by([e["pattern"], third("seconds")]), "median_delay_seconds": round(float(np.nanmedian(delay)), 1) if found.any() else None}


def compare(a, b, dates):
    d = a.astype(float) - b
    ci = evaluate.bootstrap_days(d, dates, detector.cfg()["evaluation"]["bootstrap"])
    return {"difference": round(float(d.mean()), 3), "ci95": ci, "pass": ci[0] > 0}


def unseen(days, frozen, name):
    """Found events of every pattern by the models that never saw it."""
    out = np.zeros(len(days.events), bool)
    for p in PATTERNS:
        rows = (days.events["pattern"] == p).to_numpy()
        out[rows] = days.recall(ranked(frozen, name, p), rows=rows)[0]
    return out


def version_b(days, frozen):
    """H-O3: events planted in another way, which no training used."""
    out, most = {}, detector.cfg()["repair"]["version_b"]["max_loss"]
    for n, value in (("chosen", ranked(frozen, frozen["chosen"])), ("xgboost", single("xgboost"))):
        a, b = days.recall(value)[0], days.found_b(value, days.limit(value))
        out[n] = {"A": round(float(a.mean()), 3), "B": round(float(b.mean()), 3), "ci95": evaluate.bootstrap_days(b, days.events_b["date"], detector.cfg()["evaluation"]["bootstrap"]),
                  "by_pattern": {p: round(float(x), 3) for p, x in pd.Series(b).groupby(days.events_b["pattern"].to_numpy()).mean().items()}}
    return {"detectors": out, "pass": bool(out["chosen"]["B"] >= out["chosen"]["A"] - most)}


def tables(days, frozen):
    """Everything that is reported for one split."""
    name, rule, pattern = frozen["chosen"], frozen["best_rule"], days.events["pattern"].to_numpy()
    score, dates = ranked(frozen, name), days.events["date"]
    found = {"chosen": days.recall(score), **{n: days.recall(single(n)) for n in (*detector.LEARNED, *RULES)}}
    new, base = unseen(days, frozen, name), found[rule][0]
    share = lambda f: {p: round(float(f[pattern == p].mean()), 3) for p in PATTERNS}
    rows = {p: compare(new[pattern == p], base[pattern == p], dates[pattern == p]) for p in PATTERNS}
    return {"coin_days": len(days.keys), "events": len(days.events), "detectors": {n: describe(days, *f) for n, f in found.items()},
            "recall_by_budget": {str(b): round(float(days.recall(score, b)[0].mean()), 3) for b in detector.cfg()["evaluation"]["budgets_per_day"]},
            "unseen": {"by_pattern": share(new), "best_rule": share(base), "difference": rows},
            "H-O1": compare(found["chosen"][0], base, dates), "H-O2": {"above": sum(r["difference"] > 0 for r in rows.values()), "pass": sum(r["difference"] > 0 for r in rows.values()) >= 2},
            **({"H-O3": version_b(days, frozen)} if days.events_b is not None else {})}


def strongest(days, score, n=10):
    """The highest seconds of untouched days, at least ten minutes apart: to be looked at, not proof of anything."""
    rows = []
    for (symbol, date), d in zip(days.keys, days.clean):
        s = np.nan_to_num(score(d), nan=-1.0)
        for _ in range(3):
            at = int(s.argmax())
            rows.append({"symbol": symbol, "utc": f"{date} {pd.Timestamp(at, unit='s'):%H:%M:%S}", "score": round(float(s[at]), 2)})
            s[max(at - 600, 0):at + 600] = -1
    return sorted(rows, key=lambda r: -r["score"])[:n]


def cmd_tune(a):
    if (folder() / "result_test.json").exists():
        raise ValueError("TEST was already opened: the frozen detector cannot be changed any more")
    file = folder() / "frozen.json"
    if file.exists() and read_json(folder(), "frozen.json")["settings"] == settings():
        print(markdown(read_json(folder(), "frozen.json"), None))
        return 0
    days, candidates = Days("TUNE"), detector.cfg()["candidates"]
    names = [n for n in days.clean[0] if n not in RULES]
    out = {"protocol": "L2", "settings": settings(), "libraries": libraries(), "rank": {n: TailRank.fit(days.normal(single(n))[0]).to_dict() for n in names}, "fusions": {}}
    rank = {n: TailRank(**r) for n, r in out["rank"].items()}
    for p in (None, *PATTERNS):
        key = lambda n: n if not p or n == "scan" else f"{n}|{p}"
        normal = {n: rank[key(n)](days.normal(single(key(n)))[0]) for n in detector.LEARNED}
        out["fusions"][p or "all"] = {c: Fusion.fit(channels, normal).to_dict() for c, channels in candidates.items()}
    pattern, rows = days.events["pattern"].to_numpy(), {}
    for c in candidates:
        seen, new = days.recall(ranked(out, c))[0], unseen(days, out, c)
        mean = lambda f: float(np.mean([f[pattern == p].mean() for p in PATTERNS]))
        rows[c] = {"seen": round(mean(seen), 4), "unseen": round(mean(new), 4), "mean": round((mean(seen) + mean(new)) / 2, 4)}
    out["candidates"] = rows
    out["chosen"] = max(rows, key=lambda c: rows[c]["mean"])                       # a tie goes to the simpler one, which stands first
    out["best_rule"] = max(RULES, key=lambda n: days.recall(single(n))[0].mean())
    out["limit"] = days.limit(ranked(out, out["chosen"]))
    out["tune"] = tables(days, out)
    out["strongest_untouched"] = strongest(days, ranked(out, out["chosen"]))
    write_json(folder(), "frozen.json", out)
    print(markdown(out, None))
    return 0


def cmd_test(a):
    if not (folder() / "frozen.json").exists():
        raise ValueError("nothing is frozen yet (`orderbook tune`): TEST stays closed")
    frozen = read_json(folder(), "frozen.json")
    if (folder() / "result_test.json").exists():
        print("TEST was opened before. This is the stored result; it is not computed again.\n")
        print(markdown(frozen, read_json(folder(), "result_test.json")))
        return 0
    if frozen["settings"] != settings():
        raise ValueError("the frozen detector belongs to other settings: TEST stays closed")
    if not frozen.get("check", {}).get("placebo", {}).get("pass"):
        raise ValueError("the checks of protocol L2, section 5 are missing or failed (`orderbook check`): TEST stays closed")
    days = Days("TEST")
    score = ranked(frozen, frozen["chosen"])
    found, _ = days.found(score, frozen["limit"])
    out = {"opened": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "settings": settings(), "libraries": libraries(), **tables(days, frozen),
           "with_the_limit_of_tune": {"recall": round(float(found.mean()), 3), "false_episodes_per_day": round(days.false_alerts(score, frozen["limit"]), 2)},
           "strongest_untouched": strongest(days, score)}
    write_json(folder(), "result_test.json", out)
    print(markdown(frozen, out))
    return 0


def markdown(frozen, test):
    lines = ["# L2 order book: spoofing, layering, liquidity pull", "", f"Settings {frozen['settings'][:12]}. Recall at {detector.cfg()['evaluation']['budget_per_day']} false episodes per symbol-day.", "",
             "| Candidate | Patterns shown | Pattern left out | Mean |", "|---|---|---|---|"]
    lines += [f"| {'**' + n + '**' if n == frozen['chosen'] else n} | {r['seen']:.3f} | {r['unseen']:.3f} | {r['mean']:.3f} |" for n, r in frozen["candidates"].items()]
    for title, r in (("TUNE", frozen["tune"]), ("TEST", test)):
        if r is None:
            lines += ["", "TEST: still closed."]
            continue
        lines += ["", f"## {title}: {r['coin_days']} coin-days, {r['events']} planted events", "", "| Detector | Recall | 95% | " + " | ".join(PATTERNS) + " | Delay (s) |", "|---" * (4 + len(PATTERNS)) + "|"]
        for n, d in r["detectors"].items():
            lines.append(f"| {n + (' (' + frozen['chosen'] + ')' if n == 'chosen' else ' (best rule)' if n == frozen['best_rule'] else '')} | {d['recall']:.3f} | {d['ci95'][0]:.2f} to {d['ci95'][1]:.2f} | "
                         + " | ".join(f"{d['by_pattern'][p]:.3f}" for p in PATTERNS) + f" | {d['median_delay_seconds']} |")
        u, c = r["unseen"], r["detectors"]["chosen"]
        lines += ["", "| Pattern left out of training | Chosen | Best rule | Difference | 95% |", "|---|---|---|---|---|"]
        lines += [f"| {p} | {u['by_pattern'][p]:.3f} | {u['best_rule'][p]:.3f} | {d['difference']:+.3f} | {d['ci95'][0]:+.2f} to {d['ci95'][1]:+.2f} |" for p, d in u["difference"].items()]
        word = lambda h: "passed" if h["pass"] else "failed"
        note = "" if title == "TEST" else " (only TEST decides)"
        lines += ["", f"H-O1{note}: {r['H-O1']['difference']:+.3f}, {r['H-O1']['ci95'][0]:+.3f} to {r['H-O1']['ci95'][1]:+.3f}: {word(r['H-O1'])}", f"H-O2{note}: {r['H-O2']['above']} of {len(PATTERNS)}: {word(r['H-O2'])}",
                  f"Recall by false episodes per day: {r['recall_by_budget']}", f"By size: {c['by_size']}", f"By time: {c['by_seconds']}", f"By coin: {c['by_symbol']}"]
        if "H-O3" in r:
            lines += [f"Planted in another way (version B), {n}: {x['B']:.3f} ({x['ci95'][0]:.2f} to {x['ci95'][1]:.2f}), version A {x['A']:.3f}; {x['by_pattern']}" for n, x in r["H-O3"]["detectors"].items()]
            lines.append(f"H-O3{note}: {word(r['H-O3'])}")
        if "with_the_limit_of_tune" in r:
            lines.append(f"With the limit set on TUNE: {r['with_the_limit_of_tune']}")
        s = (test if title == "TEST" else frozen)["strongest_untouched"]
        lines += ["Strongest seconds of untouched days: " + "; ".join(f"{x['symbol']} {x['utc']} ({x['score']})" for x in s)]
    return "\n".join(lines)


def cmd_pack(a):
    """Results and models only; no order-book data, which must not be passed on."""
    out = paths.data_dir() / f"{folder().name.replace('orderbook', 'orderbook_l2')}.zip"
    places = sorted({folder(), detector.place(of_round=True)})                      # an arm shares XGBoost and the scan with round 2
    files = [f for p in places for f in sorted(p.glob("*.json")) + sorted(f for d in ("main", *(f"without_{x}" for x in PATTERNS)) for f in (p / d).rglob("*") if f.is_file())]
    files += [f for f in [paths.models_dir() / detector.CHOICE] if f.exists()]
    if not files:
        raise FileNotFoundError("no order-book models yet: run `orderbook train`")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f"models/{f.relative_to(paths.models_dir()).as_posix()}")
    print(f"packed {len(files)} files, {out.stat().st_size / 1e6:.0f} MB: {out}")
    return 0

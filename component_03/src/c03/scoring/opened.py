"""`score test`: open TEST once with everything frozen (protocols S4 and T1).

Every detector scores the untouched minutes of TEST and the planted days. `Static` does it with one set of models,
`Refreshed` with the models of each month. The hypotheses are measured in one place, the same way for both.
"""
import datetime as dt
import logging

import numpy as np
import pandas as pd

from c03.common import config, paths
from c03.common.versions import libraries
from c03.features import build as features
from c03.features.trade_features import feature_names
from c03.models import refresh
from c03.models.base import read_json, write_json
from c03.scoring import integrity, refreshed, run
from c03.scoring.fusion import Fusion, TailRank, detectors_of
from c03.synth import plan

log = logging.getLogger("c03.scoring")
PLANTED = {"A": (False, "A"), "B": (False, "B"), "F8 A": ("fake_breakout", "A"), "F8 B": ("fake_breakout", "B")}      # name of the set: (kind of injected days, version)
PLACEBO = {v: ("placebo", v) for v in ("A02", "A20")}
SETS, STARTED = {**PLANTED, **PLACEBO}, "test_started.json"


# ------------------------------------------------------------------ the planted days
def event_files(name):
    """Event tables of the planted days of one set; an error if a day is missing or was built with other settings."""
    kind, version = SETS[name]
    stamp, split = plan.settings_hash(kind), config.load("placebo")["split"] if kind == "placebo" else "TEST"
    files = [f for f in sorted((paths.injected_dir(kind) / version / "events").glob("*.parquet")) if features.split_of(np.array([f.stem.split("_")[1]]))[0] == split]
    if not files:
        raise FileNotFoundError(f"no planted {split} days ({name}): run `synth days{' --' + kind.replace('_', '-') if kind else ''}` first")
    old = [f.name for f in files if not features.is_current(f, synth_config=stamp)]
    if old:
        raise FileNotFoundError(f"{old[0]} was built with other synth settings")
    return files


def planted_days(name):
    """({(symbol, date): features of the real day before and of the planted day}, events). The features are built here, not before."""
    kind, version = SETS[name]
    store, out, days, files = str(paths.data_dir() / "barstore_v2"), paths.data_dir() / "features" / ("placebo" if kind == "placebo" else f"test_opened/{kind or 'main'}"), {}, event_files(name)
    for f in files:
        symbol, date = f.stem.split("_")
        features.build_injected_day(store, paths.injected_dir(kind), out, plan.settings_hash(kind), version, symbol, date)
        day = pd.Timestamp(date, tz="UTC")
        before = pd.read_parquet(paths.data_dir() / "features" / f"{symbol}.parquet", filters=[("ts_utc", ">=", day - pd.Timedelta(days=1)), ("ts_utc", "<", day)])
        days[symbol, date] = pd.concat([before, pd.read_parquet(out / "injected" / version / f.name)])[feature_names()].to_numpy(np.float32)
    return days, pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


# ------------------------------------------------------------------ scoring
def mean_scores(models, z, minutes):
    """{name: mean over the seeds} of every minute of z."""
    return {n: np.mean([run.score_minutes(m, z, minutes) for m in seeds], axis=0) for n, seeds in models.items()}


def without_column(family):
    return f"without {family}"


class Static:
    """The score of `score dev`: the same models for the whole period."""

    def __init__(self, det, frozen):
        self.det, self.frozen, self.levels = det, frozen, frozen["levels"]
        self.rank, self.fusion = {n: TailRank(**r) for n, r in frozen["rank"].items()}, Fusion.from_dict(frozen["fusion"])
        self.columns = ("fused", *run.SINGLE, *run.RULES)

    def fused(self, values):
        return self.fusion({n: self.rank[n](values[n]) for n in self.fusion.inputs})

    def score_all(self, pieces):
        """pieces: {key: minutes}. Returns {key: {column: values}}; besides the detectors one column per family that was left out."""
        out = {k: {} for k in pieces}
        for n, seeds in self.det.models.items():
            for k, z in pieces.items():
                out[k] |= mean_scores({n: seeds}, z, self.det.W)
            log.info("scored %s", n)
        for k in pieces:
            out[k]["fused"] = self.fused(out[k])
        for family, saved in self.frozen["left_out"].items():
            models = {n: [m] for n, m in self.det.without(family).items()}
            rank, fusion = {n: TailRank(**r) for n, r in saved["rank"].items()}, Fusion.from_dict(saved["fusion"])
            for k, z in pieces.items():
                other = {n: rank[n](v) for n, v in mean_scores(models, z, self.det.W).items()}
                out[k][without_column(family)] = fusion({n: other[n] if n in other else self.rank[n](out[k][n]) for n in fusion.inputs})
            log.info("scored without %s", family)
        return out


class Refreshed:
    """The adopted score of protocol M4: every minute by the models of its own month. Detectors are given as ranks, the simple rules as scores."""

    def __init__(self, det, frozen, chosen):
        self.det, self.static, self.levels = det, Static(det, frozen), chosen["levels"]
        self.channels = chosen["candidates"][chosen["chosen"]]["channels"]
        self.inputs = [n for c in self.channels for n in c]
        self.families, self.columns = sorted(frozen["left_out"]), ("fused", "without_refresh", *self.inputs, *run.RULES)
        s = config.load("splits")["splits"]
        self.months, self.live = refresh.months(s["DEV"]["start"], s["TEST"]["end"]), s["LIVE_T"]["start"]
        self.scored_months, self.names = refresh.months(s["TEST"]["start"], s["TEST"]["end"]), detectors_of(self.channels)
        missing = [j for m in (*self.scored_months, self.live) for j in refresh.jobs_of(m, [(s["TEST"]["start"], s["TEST"]["end"])], self.names, self.families) if not refresh.is_ready(refresh.folder(m, *j))]
        if missing:
            raise ValueError(f"{len(missing)} models of the TEST months are missing: run `models test_months` first")
        self.month_ranks = {}

    def score_all(self, pieces, dates):
        """dates: {key: day of every minute}. The week before TEST is scored by the models of its own month, as it would have been live."""
        out = {k: {n: np.full(len(z), np.nan) for n in (*self.inputs, "fused", *map(without_column, self.families))} for k, z in pieces.items()}
        month_of = {k: refresh.month_of(d, self.months) for k, d in dates.items()}
        dev = run.Dev(self.det, score=False)
        for name in [m for m in self.months if any((x == m).any() for x in month_of.values())]:
            month = refreshed.Month(name, dev, self.det.store, self.inputs)
            fusion = self.keep(month)
            left_out = {f: month.without(f) for f in self.families} if name in self.scored_months else {}
            fusion_without = {f: Fusion.fit(self.channels, {**month.usual, **usual}) for f, (_, _, usual) in left_out.items()}
            for k, z in pieces.items():
                at = np.flatnonzero(month_of[k] == name)
                if not len(at):
                    continue
                lo = max(at[0] - 200, 0)                              # minutes the first windows look back to
                ranks = lambda models, rank: {n: rank[n](s[at[0] - lo:]) for n, s in mean_scores(models, z[lo:at[-1] + 1], month.W).items()}
                here = ranks(month.models, month.rank)
                here["fused"] = fusion(here)
                for f, (models, rank, _) in left_out.items():
                    here[without_column(f)] = fusion_without[f]({**here, **ranks(models, rank)})
                for n, v in here.items():
                    out[k][n][at] = v
            log.info("%s is scored", name)
        self.keep(refreshed.Month(self.live, dev, self.det.store, self.inputs))
        self.add_static(pieces, out)
        return out

    def keep(self, month):
        """The fusion of a month; ranks and fusion are stored for the live service."""
        fusion = Fusion.fit(self.channels, month.usual)
        self.month_ranks[month.month] = {"rank": {n: r.to_dict() for n, r in month.rank.items()}, "fusion": fusion.to_dict()}
        return fusion

    def add_static(self, pieces, out):
        """The simple rules, and the score without refresh for H-S10."""
        need = {*run.RULES, *self.static.fusion.inputs}
        for k, z in pieces.items():
            s = mean_scores({n: self.det.models[n] for n in need}, z, self.det.W)
            out[k] |= {n: s[n] for n in run.RULES} | {"without_refresh": self.static.fused(s)}
        log.info("scored the rules and the score without refresh")


# ------------------------------------------------------------------ TEST, once
def measure(history, scored, events, scorer, out):
    """All hypotheses. scored: {set: {(symbol, date): {column: 1440 values}}}"""
    n_days = sum(len(t) for t in history.period().values()) / 1440
    out |= {"clean_symbol_days": round(n_days), "events": {v: len(e) for v, e in events.items()}, "detectors": {}}
    family, dates, found = events["A"]["family"].to_numpy(), events["A"]["date"], {}

    def recall(column, v):
        clean, at = history.days(column)
        return run.recall(clean, at, n_days, {k: t[column] for k, t in scored[v].items()}, events[v])

    for n in scorer.columns:
        r = {v: recall(n, v) for v in events}
        found[n] = {v: x[0] for v, x in r.items()}
        out["detectors"][n] = {v: run.describe(*r[v], events[v]) for v in events}

    def against(other, v="A", limit=0.0):
        d, ci = run.compare(found["fused"][v], found[other][v], events[v]["date"])
        return {"against": other, "difference": d, "ci95": ci, "pass": bool(ci[0] > limit)}

    best = {v: max(run.RULES, key=lambda n: found[n][v].mean()) for v in ("A", "F8 A")}
    drop = float(found["fused"]["A"].mean() - found["fused"]["B"].mean())
    out |= {"H-S1": against(best["A"]), "H-S2": against("xgboost", limit=-0.05), "H-S3": {"A_minus_B": round(drop, 3), "pass": drop <= 0.10}, "H-S9": against(best["F8 A"], "F8 A")}
    if "without_refresh" in found:
        out["H-S10"] = against("without_refresh")

    rows, f8 = {}, {}
    for x in sorted(set(family)):
        got = float(recall(without_column(x), "A")[0][family == x].mean())
        base = max(float(found[n]["A"][family == x].mean()) for n in run.RULES)
        rows[x] = {"unseen": round(got, 3), "best_rule": round(base, 3), "above": got > base}
        f8[x] = round(float(recall(without_column(x), "F8 A")[0].mean()), 3)
    above = sum(r["above"] for r in rows.values())
    out["H-S8"], out["F8_without"] = {"families": rows, "above": above, "pass": above >= 4}, f8

    levels, period = scorer.levels, (history.first, history.last)
    b = run.burden(history, *period, levels["alert"], levels["adaptive"])
    inside = [0.7 <= x <= 1.3 for x in b["months"].values()]
    out |= {"H-S6": {"alert_share_over_level": b["alert_share_over_level"], "pass": 0.7 <= b["alert_share_over_level"] <= 1.3},
            "H-S7": {"months_inside": sum(inside), "months": len(inside), "pass": sum(inside) >= 0.8 * len(inside)}, "burden": b, "adaptive": levels["adaptive"],
            "burden_fixed_level": run.burden(history, *period, levels["alert"], adaptive=False),
            "alert_recall": run.alert_recall(history, levels, {v: {k: t["fused"] for k, t in x.items()} for v, x in scored.items()}, events)}
    return out


def start(content):
    """Note the first start. A stopped run may go on, but only with the same settings."""
    f = run.folder() / STARTED
    if f.exists():
        before = read_json(run.folder(), STARTED)
        if {k: before[k] for k in content} != content:
            raise ValueError("TEST was opened with other settings: nothing can be changed any more")
        return before["opened"]
    opened = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    write_json(run.folder(), STARTED, {"opened": opened, **content})
    return opened


def cmd_test(a):
    frozen = read_json(run.folder(), "frozen.json")
    if frozen["settings"] != run.settings():
        raise ValueError("the frozen score belongs to other settings: TEST stays closed")
    if (run.folder() / "result_test.json").exists():
        print("TEST was opened before. This is the stored result; it is not computed again.\n")
        print(markdown(read_json(run.folder(), "result_test.json")))
        return 0
    if not (run.folder() / "refresh.json").exists():
        raise ValueError("protocol M4 is not decided yet (`score refresh`): TEST stays closed")
    chosen = read_json(run.folder(), "refresh.json")
    if (chosen["settings"], chosen["refresh"]) != (run.settings(), refresh.settings()):
        raise ValueError("the refreshed score belongs to other settings: TEST stays closed")
    from c03.scoring import placebo
    placebo.require_pass()
    for name in PLANTED:
        event_files(name)                                                        # everything has to be there before anything is opened
    det, period = run.Detectors(), config.load("splits")["splits"]["TEST"]
    scorer = Refreshed(det, frozen, chosen) if chosen["adopted"] else Static(det, frozen)
    opened = start({"settings": run.settings(), "refresh": refresh.settings(), "adopted": chosen["adopted"], "fake_breakout": plan.settings_hash("fake_breakout")})

    pieces, dates, events = {}, {}, {}
    for symbol in config.load("data")["symbols"]:
        times, pieces[symbol] = run.History.read(symbol, period["start"], period["end"])
        dates[symbol] = times.dt.strftime("%Y-%m-%d").to_numpy()
    for v in PLANTED:
        days, events[v] = planted_days(v)
        for (symbol, date), z in days.items():
            pieces[v, symbol, date], dates[v, symbol, date] = z, np.full(len(z), date)          # the day before belongs to the models of the planted day
    values = scorer.score_all(pieces, dates) if chosen["adopted"] else scorer.score_all(pieces)
    history = run.History(det, period["start"], period["end"], score=lambda symbol, *_: values[symbol])
    history.add_fused(lambda t: t["fused"])
    scored = {v: {k[1:]: {n: x[-1440:] for n, x in t.items()} for k, t in values.items() if isinstance(k, tuple) and k[0] == v} for v in PLANTED}
    out = measure(history, scored, events, scorer, {"protocol": "T1", "opened": opened, "settings": run.settings(), "libraries": libraries(), "chosen": chosen["chosen"] if chosen["adopted"] else frozen["chosen"], "adopted": chosen["adopted"]})
    if chosen["adopted"]:
        write_json(run.folder(), "month_ranks.json", scorer.month_ranks)
    write_json(run.folder(), "result_test.json", out)
    history.tables = {s: t.drop(columns=[c for c in t if c.startswith("without")]) for s, t in history.tables.items()}
    run.save_scores(history)
    det.store.clear()
    print(markdown(out))
    return 0


def markdown(t):
    word = lambda p: "passed" if p else "**FAILED**"
    ci = lambda c: f"[{c[0]:+.3f}, {c[1]:+.3f}]"
    diff = lambda h: f"{t[h]['difference']:+.3f} {ci(t[h]['ci95'])} against {t[h]['against']}"
    families = list(t["H-S8"]["families"])
    lines = [f"# TEST (protocol T1, opened once, {t['opened']})", f"Score {t['chosen']}, {'refreshed every month' if t['adopted'] else 'without refresh'}. {t['clean_symbol_days']} untouched symbol-days; planted events: " + ", ".join(f"{v} {n}" for v, n in t["events"].items()) + ".", "",
             "| Detector | Recall A (95% CI) | Recall B | F8, never shown, A (95% CI) | F8 B | Median delay, min |", "|---|---|---|---|---|---|"]
    r = lambda x: f"{x['recall']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]"
    lines += [f"| {n} | {r(v['A'])} | {v['B']['recall']:.3f} | {r(v['F8 A'])} | {v['F8 B']['recall']:.3f} | {v['A']['median_delay']} |" for n, v in t["detectors"].items()]
    lines += ["", "### By family (A)", "| Detector | " + " | ".join(families) + " |", "|---" * (len(families) + 1) + "|",
              *[f"| {n} | " + " | ".join(f"{v['A']['by_family'][f]:.2f}" for f in families) + " |" for n, v in t["detectors"].items()], "",
              "### Families never shown", "| Family | Fused, unseen | Best simple rule | F8 found by the same models |", "|---|---|---|---|",
              *[f"| {f} | {v['unseen']:.2f} | {v['best_rule']:.2f} | {t['F8_without'][f]:.2f} |" for f, v in t["H-S8"]["families"].items()], "", "| ID | Measured | Verdict |", "|---|---|---|",
              f"| H-S1 | {diff('H-S1')} | {word(t['H-S1']['pass'])} |", f"| H-S2 | {diff('H-S2')} | {word(t['H-S2']['pass'])} |",
              f"| H-S3 | recall A - B = {t['H-S3']['A_minus_B']:+.3f} | {word(t['H-S3']['pass'])} |"]
    b, fixed, a = t["burden"], t["burden_fixed_level"], t["alert_recall"]
    lines += [f"| H-S6 | ALERT minutes are {b['alert_share_over_level']:.2f} times the level, {b['episodes_per_day']:.2f} episodes per symbol-day | {word(t['H-S6']['pass'])} |",
              f"| H-S7 | {t['H-S7']['months_inside']} of {t['H-S7']['months']} symbol-months inside 0.7 to 1.3 | {word(t['H-S7']['pass'])} |",
              f"| H-S8 | above the best simple rule in {t['H-S8']['above']} of {len(families)} unseen families | {word(t['H-S8']['pass'])} |",
              f"| H-S9 | F8: {diff('H-S9')} | {word(t['H-S9']['pass'])} |"]
    if "H-S10" in t:
        lines.append(f"| H-S10 | {diff('H-S10')} | {word(t['H-S10']['pass'])} |")
    if t["adaptive"]:
        lines += ["", f"The same level without adaptation: ALERT minutes {fixed['alert_share_over_level']:.2f} times the level, {fixed['episodes_per_day']:.2f} episodes per symbol-day."]
    lines += ["", "| Events that reach | " + " | ".join(a) + " |", "|---" * (len(a) + 1) + "|", *[f"| {s} | " + " | ".join(f"{x[s]:.3f}" for x in a.values()) + " |" for s in ("ALERT", "WATCH or ALERT")]]
    return "\n".join(lines) + "\n"

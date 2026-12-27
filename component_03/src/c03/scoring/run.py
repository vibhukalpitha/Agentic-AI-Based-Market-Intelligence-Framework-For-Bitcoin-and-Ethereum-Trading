"""Commands: python -m c03 score <dev | refresh | test | report | pack>   (protocols S4, M4)

  dev     choose and freeze the fused score on DEV, set the ALERT level on CAL, hypotheses H-S4 and H-S5
  refresh the same choice with models that are refreshed every month; adopted or not by the rule of protocol M4
  test    open TEST once with the frozen settings: H-S1, H-S2, H-S3, H-S6, H-S7
  report  results/S4.md
  pack    frozen settings, results and scored minutes in one small zip for the laptop
"""
import argparse
import datetime as dt
import logging
import zipfile

import numpy as np
import pandas as pd

from c03.common import config, paths
from c03.common import logging as c03_logging
from c03.common.hashing import sha256_config
from c03.common.versions import libraries
from c03.features import build as features
from c03.features.trade_features import feature_names
from c03.models import evaluate, pump_check, relations, scan, train, unseen
from c03.models.base import read_json, write_json
from c03.scoring import integrity
from c03.scoring.fusion import Fusion, TailRank
from c03.scoring.saved import Saved, Store, fingerprint
from c03.synth import plan

log = logging.getLogger("c03.scoring")
RULES = ("max_z", "price_only", "isolation_forest", "one_liner")
LONG = {"sequence_known": "known", "sequence_unknown": "unknown"}      # the two outputs of the sequence transformer (protocol M2)
ADDED = (("H-G1", "graph network added to SEQ4A, unseen families"), ("H-G2", "graph network alone, with against without edges"), ("H-N1", "scan added to SEQ4A, unseen families"))
SINGLE = train.MAIN + tuple(LONG) + ("xgboost_disturbed",) + tuple(relations.CLASSES) + ("scan",)


def folder(repair_round=None):
    return paths.models_dir() / f"s4_round{repair_round or config.load('scoring')['repair_round']}"


def settings():
    return sha256_config({"models": unseen.settings(), "relations": relations.settings(), "scan": scan.settings(), "scoring": config.load("scoring")})


class Detectors:
    """All detectors of the kept M1 round. A score is the mean over the seeds."""

    def __init__(self):
        root, cfg = train.round_folder(), config.load("models")
        self.result = read_json(root, "result_M1.json")
        self.W, self.arm, self.root, self.seeds = self.result["window_minutes"], self.result["arm"], root, cfg["seeds"]
        self.store = Store(folder() / "unfinished", [folder(k) / "unfinished" for k in range(1, config.load("scoring")["repair_round"])])
        self.models = {n: self.load(n, cfg["seeds"]) for n in train.MAIN + ("isolation_forest",)}
        seeds = config.load("unseen")["seeds"]
        long = [self.load_long(s) for s in seeds]
        self.models |= {n: [m[n] for m in long] for n in LONG}
        self.models["xgboost_disturbed"] = [Saved(unseen.load("xgboost_disturbed", s), fingerprint(unseen.folder("xgboost_disturbed", s)), self.store) for s in seeds]
        self.models |= {n: [Saved(relations.load(n, s), fingerprint(relations.folder(n, s)), self.store) for s in relations.seeds(n)] for n in relations.CLASSES}
        self.models |= {n: self.load(n, cfg["seeds"][:1]) for n in ("max_z", "one_liner")}
        self.models["scan"] = [scan.load()]                                    # faster to compute than to keep
        self.models["price_only"] = [pump_check.PriceOnly()]

    def load(self, name, seeds, tag="main"):
        places = [train.model_folder(self.root, self.arm, tag, name, self.W, s) for s in seeds]
        return [Saved(train.load_model(f), fingerprint(f), self.store) for f in places]

    def load_long(self, seed, left_out=None):
        """{name: detector} for the two outputs of one sequence transformer."""
        m, mark = unseen.load("sequence_transformer", seed, left_out), fingerprint(unseen.folder("sequence_transformer", seed, left_out))
        return {n: Saved(m.job(j), mark, self.store) for n, j in LONG.items()}

    def without(self, family):
        """{name: detector} of the models that never saw `family` (one seed)."""
        return {n: self.load(n, self.seeds[:1], f"without_{family}")[0] for n in train.SUPERVISED} | self.load_long(config.load("unseen")["seeds"][0], family)

    def score(self, score_one, names=None):
        """score_one(model) -> array; returns {name: mean over seeds}."""
        out = {}
        for n in names or self.models:
            out[n] = np.mean([score_one(m) for m in self.models[n]], axis=0)
            log.info("scored %s", n)
        return out


def score_minutes(model, z, minutes):
    """Score of every minute whose whole window is known; NaN elsewhere."""
    minutes = getattr(model, "minutes", None) or minutes
    bad = np.r_[0, np.cumsum(np.isnan(z).any(axis=1))]
    ends = np.arange(minutes - 1, len(z))
    ends = ends[bad[ends + 1] == bad[ends - minutes + 1]]
    out = np.full(len(z), np.nan)
    part = 1_500_000 // minutes
    for k in range(0, len(ends), part):
        e = ends[k:k + part]
        out[e] = model.score(z[e[:, None] + np.arange(1 - minutes, 1)])
    return out


class History:
    """Real minutes of one period (without synthetic events) for both symbols, scored by all detectors, with the week before it."""

    def __init__(self, detectors, first, last, score=None):
        """score(symbol, times, z) -> {name: values}; by default the detectors score all minutes."""
        self.W = detectors.W
        self.first, self.last, self.tables, self.z = first, last, {}, {}
        for symbol in config.load("data")["symbols"]:
            times, z = self.read(symbol, first, last)
            s = score(symbol, times, z) if score else detectors.score(lambda m: score_minutes(m, z, detectors.W))
            self.z[symbol] = z
            self.tables[symbol] = pd.DataFrame({"ts_utc": times.to_numpy(), **s})
            self.tables[symbol]["date"] = pd.DatetimeIndex(self.tables[symbol]["ts_utc"]).strftime("%Y-%m-%d")

    @staticmethod
    def read(symbol, first, last):
        """(times, z-values) of the real minutes of a period and of the week before it."""
        start = pd.Timestamp(first, tz="UTC") - pd.Timedelta(days=config.load("scoring")["reference_days"] + 1)
        t = pd.read_parquet(paths.data_dir() / "features" / f"{symbol}.parquet", filters=[("ts_utc", ">=", start), ("ts_utc", "<", pd.Timestamp(last, tz="UTC") + pd.Timedelta(days=1))])
        return t["ts_utc"], t[feature_names()].to_numpy(np.float32)

    def ranks_with(self, rank, other):
        """Per symbol the ranks of all detectors, where `other` = {name: (model, rank)} replaces some."""
        return {s: {**{n: r(t[n]) for n, r in rank.items()}, **{n: r(score_minutes(m, self.z[s], self.W)) for n, (m, r) in other.items()}} for s, t in self.tables.items()}

    def add_fused(self, fused):
        for t in self.tables.values():
            t["fused"] = fused(t)
            t["p"] = integrity.p_values(t["fused"])

    def days(self, column, first=None, last=None):
        """One column inside the period, symbol after symbol, with positions that keep symbols and gaps apart."""
        parts = []
        for k, t in enumerate(self.tables.values()):
            use = ((t["date"] >= (first or self.first)) & (t["date"] <= (last or self.last))).to_numpy()
            parts.append((t[column].to_numpy()[use], np.flatnonzero(use) + k * 10_000_000))
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

    def period(self, first=None, last=None):
        """{symbol: its minutes from day `first` to day `last`}, by default the whole period without the week before it."""
        return {s: t[(t["date"] >= (first or self.first)) & (t["date"] <= (last or self.last))] for s, t in self.tables.items()}

    def day_with_past(self, symbol, date, day_scores):
        """p-values of an injected day: the untouched week before it, then the injected minutes."""
        t = self.tables[symbol]
        before = t.loc[t["date"] < date, "fused"].to_numpy()[-config.load("scoring")["reference_days"] * 1440:]
        return integrity.p_values(np.r_[before, day_scores])[-1440:]


def recall(clean, positions, n_days, day_scores, events, budget=None):
    """0/1 per event at the threshold that gives `budget` false episodes per clean day."""
    ev = config.load("models")["evaluation"]
    ok = ~np.isnan(clean)
    limit = evaluate.threshold(clean[ok], positions[ok], n_days, budget or ev["primary_budget"], ev["episode_gap_minutes"])
    return evaluate.detected(events, day_scores, limit, ev["grace_minutes"])


def compare(found, base, dates):
    """Recall difference of two detectors on the same events with its 95% interval over days."""
    d = found.astype(float) - base.astype(float)
    return round(float(d.mean()), 3), evaluate.bootstrap_days(d, dates, config.load("models")["evaluation"]["bootstrap"])


def describe(found, delay, events):
    boot = config.load("models")["evaluation"]["bootstrap"]
    return {**evaluate.summary(found[None], events, boot), "median_delay": round(float(np.nanmedian(delay)), 1) if found.any() else None}


# ------------------------------------------------------------------ DEV and CAL
class Dev:
    """The minutes of M1's DEV evaluation, scored by all detectors and by the models that never saw one family."""

    def __init__(self, detectors, score=True):
        self.data, self.det = train.load_data(), detectors
        self.run = train.Run(self.data, detectors.root, detectors.arm)
        i, cfg = self.data.info, config.load("scoring")
        normal = self.data.usable_stretches(self.data.clean_minutes(split="TRAIN"), config.load("unseen")["sequence_transformer"]["minutes"])
        self.ref = np.sort(np.random.default_rng(4).choice(normal, min(cfg["rank_reference"], len(normal)), replace=False))
        self.rows = {v: np.flatnonzero(((i.version == v) & (i.split == "DEV")).to_numpy()) for v in ("A", "B")}
        self.all = np.unique(np.r_[self.ref, self.run.dev_clean, self.rows["A"], self.rows["B"]])
        if score:
            self._rank_all()

    def _rank_all(self):
        self.scores = self.det.score(self._score)
        self.rank = {n: TailRank.fit(self.at(s, self.ref)) for n, s in self.scores.items()}
        self.ranks, self.rank_without = {n: self.rank[n](s) for n, s in self.scores.items()}, {}

    def at_ref(self, ranks):
        return {n: self.at(r, self.ref) for n, r in ranks.items()}

    def _score(self, model):
        return self.run.score(model, self.all, self.det.W)

    def at(self, values, rows):
        return values[np.searchsorted(self.all, rows)]

    def recall(self, values, version="A", budget=None):
        i = self.data.info
        rows = self.rows[version]
        g = pd.Series(self.at(values, rows)).groupby([i.symbol.to_numpy()[rows], i.date.to_numpy()[rows]])
        return recall(self.at(values, self.run.dev_clean), self.run.dev_clean, self.run.n_clean_days, {k: x.to_numpy() for k, x in g}, self.run.events[version], budget)

    def without(self, family):
        """Ranks when the trained detectors never saw `family` (one seed, as in M1)."""
        out, self.rank_without[family] = dict(self.ranks), {}
        for n, model in self.det.without(family).items():
            s = self._score(model)
            self.rank_without[family][n] = TailRank.fit(self.at(s, self.ref))
            out[n] = self.rank_without[family][n](s)
        return out


class Pumps:
    """The 52 real pumps of late 2019 (development data)."""

    def __init__(self, detectors, rank):
        self.files = train.pump_files()
        with pump_check.ProcessPoolExecutor(2, mp_context=pump_check.SPAWN) as pool:
            data = list(pool.map(pump_check.read_event, self.files))
        self.announced, self.coins = [a for _, a in data], [pump_check.coin(f) for f in self.files]
        joined = detectors.score(lambda m: np.concatenate([pump_check.score_minutes(m, z, getattr(m, "minutes", None) or detectors.W) for z, _ in data]))
        self.cuts = np.cumsum([len(z) for z, _ in data])[:-1]
        self.ranks = {n: rank[n](s) for n, s in joined.items()}

    def measure(self, values):
        return pump_check.measure(np.split(values, self.cuts), self.announced, config.load("models")["evaluation"])


def choose(dev, pumps, left_out, candidates):
    """Protocol M2, section 4: (table, fusions, unseen events found, name of the choice)."""
    family = dev.run.events["A"]["family"].to_numpy()
    table, fusions, new_kinds = {}, {}, {}
    for n, channels in candidates.items():
        fusions[n] = Fusion.fit(channels, dev.at_ref(dev.ranks))
        unseen_found = np.zeros(len(family), bool)
        for x, ranks in left_out.items():
            unseen_found |= (family == x) & dev.recall(Fusion.fit(channels, dev.at_ref(ranks))(ranks))[0]
        new_kinds[n] = unseen_found
        seen, real = dev.recall(fusions[n](dev.ranks))[0].mean(), pumps.measure(fusions[n](pumps.ranks))[0].mean()
        new = float(np.mean([unseen_found[family == x].mean() for x in left_out]))
        table[n] = {"channels": channels, "seen": round(float(seen), 3), "unseen": round(new, 3), "real_pumps": round(float(real), 3), "mean": round(float(np.mean([seen, new, real])), 4),
                    "unseen_by_family": {x: round(float(unseen_found[family == x].mean()), 3) for x in left_out}}
        log.info("%s: %s", n, table[n])
    best = max(t["mean"] for t in table.values())
    name = next(n for n, t in table.items() if t["mean"] >= best - config.load("scoring")["tie_margin"])
    return table, fusions, new_kinds, name


def graph_and_scan(new_kinds, alone, dates):
    """H-G1 and H-G2 (protocol M3), H-N1 (protocol M5)."""
    out = {}
    for h, (with_it, without_it) in {"H-G1": (new_kinds["SEQ4AG"], new_kinds["SEQ4A"]), "H-G2": (alone["feature_graph"], alone["feature_graph_no_edges"]), "H-N1": (new_kinds["SEQ4A_S"], new_kinds["SEQ4A"])}.items():
        d, ci = compare(with_it, without_it, dates)
        out[h] = {"with": round(float(with_it.mean()), 3), "without": round(float(without_it.mean()), 3), "difference": d, "ci95": ci, "pass": ci[0] > 0}
    return out


def set_levels(out, history, dev, fused_dev):
    """Protocol S4, section 4: ALERT and WATCH on CAL, and how many DEV events reach them."""
    cfg, s, events = config.load("scoring"), config.load("splits")["splits"], dev.run.events
    cal = (s["CAL"]["start"], s["CAL"]["end"])
    p = [t["p"].to_numpy() for t in history.period(*cal).values()]
    alert = integrity.budget_level(p, cfg["alert_budget_per_day"], cfg["episode_gap_minutes"])
    ratio = cfg["p_levels"]["watch"] / cfg["p_levels"]["alert"]
    fixed = burden(history, *cal, alert, adaptive=False)
    adaptive = burden(history, *cal, alert, adaptive=True)
    out["levels"] = {"alert": alert, "watch": round(alert * ratio, 6), "adaptive": adaptive["distance"] < fixed["distance"] and adaptive["episodes_per_day"] <= cfg["alert_budget_per_day"], "CAL_fixed": fixed, "CAL_adaptive": adaptive}
    out["dev_alert_recall"] = alert_recall(history, out["levels"], {"A": injected_days(dev, fused_dev, "A"), "B": injected_days(dev, fused_dev, "B")}, events)
    pot = integrity.pot_threshold(history.days("fused", s["DEV"]["start"], s["DEV"]["end"])[0], alert)
    x, q = history.days("fused", *cal)[0], history.days("p", *cal)[0]
    ours, theirs = q <= alert, x > pot
    out["spot"] = {"threshold": round(pot, 4), "share_ours": round(float(ours.mean()), 5), "share_spot": round(float(theirs.mean()), 5),
                   "both_of_either": round(float((ours & theirs).sum() / max((ours | theirs).sum(), 1)), 3)}


def cmd_dev(a):
    if (folder() / "result_test.json").exists():
        raise ValueError("TEST was already opened: the frozen score cannot be changed any more")
    if (folder() / "frozen.json").exists() and read_json(folder(), "frozen.json")["settings"] == settings():
        print(markdown(read_json(folder(), "frozen.json"), None))              # finished before
        return 0
    cfg, det = config.load("scoring"), Detectors()
    ev, last_train = config.load("models")["evaluation"], config.load("splits")["splits"]["TRAIN"]["end"]
    dev = Dev(det)
    pumps = Pumps(det, dev.rank)
    events, family = dev.run.events, dev.run.events["A"]["family"].to_numpy()
    left_out = {x: dev.without(x) for x in sorted(set(family))}

    table, fusions, new_kinds, name = choose(dev, pumps, left_out, cfg["candidates"])
    chosen = fusions[name]
    out = {"protocol": "S4", "settings": settings(), "libraries": libraries(), "candidates": table, "chosen": name, "fusion": chosen.to_dict()}

    # DEV and pump tables with the frozen weights
    fused_dev, fused_pumps = chosen(dev.ranks), chosen(pumps.ranks)
    columns = {"fused": (fused_dev, fused_pumps), **{n: (dev.ranks[n], pumps.ranks[n]) for n in SINGLE + RULES}}
    out["detectors"] = {}
    price = pumps.measure(pumps.ranks["price_only"])[0]
    for n, (d, p) in columns.items():
        found, chance = pumps.measure(p)
        out["detectors"][n] = {**{v: describe(*dev.recall(d, v), events[v]) for v in ("A", "B")},
                               "recall_by_budget": {str(b): round(float(dev.recall(d, "A", b)[0].mean()), 3) for b in ev["budgets_per_day"]},
                               "pumps": {"recall": round(float(found.mean()), 3), "chance": round(float(chance.mean()), 3),
                                         "above_chance_ci95": evaluate.bootstrap_days(found - chance, pumps.coins, ev["bootstrap"])}}
    f = out["detectors"]["fused"]["pumps"]
    out["H-S5"] = {**f, "price_only": round(float(price.mean()), 3), "pass": bool(f["above_chance_ci95"][0] > 0 and f["recall"] >= price.mean() - 0.05)}

    # H-S4: families no detector and no channel was shown
    rows, rules = {}, {n: dev.recall(dev.ranks[n])[0] for n in RULES}
    for x in left_out:
        base = max(float(r[family == x].mean()) for r in rules.values())
        rows[x] = {"unseen": table[name]["unseen_by_family"][x], "seen": out["detectors"]["fused"]["A"]["by_family"][x], "best_rule": round(base, 3), "above": float(new_kinds[name][family == x].mean()) > base}
    out["H-S4"] = {"families": rows, "above": sum(r["above"] for r in rows.values()), "pass": sum(r["above"] for r in rows.values()) >= 4}

    # protocols M3 and M5: do the graph and the scan add anything?
    out |= graph_and_scan(new_kinds, {n: dev.recall(dev.ranks[n])[0] for n in ("feature_graph", "feature_graph_no_edges")}, events["A"]["date"])

    # section 4: levels on CAL
    s = config.load("splits")["splits"]
    fused = lambda t: chosen({n: dev.rank[n](t[n]) for n in chosen.inputs})
    history = History(det, s["DEV"]["start"], s["CAL"]["end"])
    history.add_fused(fused)
    set_levels(out, history, dev, fused_dev)
    out["rank"] = {n: dev.rank[n].to_dict() for n in columns if n != "fused"}
    out["left_out"] = {x: {"rank": {n: r.to_dict() for n, r in dev.rank_without[x].items()}, "fusion": Fusion.fit(chosen.channels, dev.at_ref(left_out[x])).to_dict()} for x in left_out}
    write_json(folder(), "frozen.json", out)
    save_scores(history)
    print(markdown(out, None))
    return 0


def injected_days(dev, values, version):
    i, rows = dev.data.info, dev.rows[version]
    return {k: g.to_numpy() for k, g in pd.Series(dev.at(values, rows)).groupby([i.symbol.to_numpy()[rows], i.date.to_numpy()[rows]])}


def level_path(p, alert, adaptive):
    return integrity.adaptive_level(p, alert, config.load("scoring")["aci_step"]) if adaptive else np.full(len(p), alert)


def burden(history, first, last, alert, adaptive):
    """How often ALERT really happens on untouched real days, in total and per symbol-month."""
    gap, rates, months, n_episodes, days = config.load("scoring")["episode_gap_minutes"], [], {}, 0, 0.0
    period, total = history.period(first, last), 0
    for symbol, t in period.items():
        total += len(t) / 1440
        p = t["p"].to_numpy()
        hit, ok = p <= level_path(p, alert, adaptive), ~np.isnan(p)
        rates.append((hit.sum(), ok.sum()))
        n_episodes, days = n_episodes + len(integrity.episodes(hit, gap)), days + ok.sum() / 1440
        for m, g in pd.DataFrame({"m": t["date"].str[:7].to_numpy(), "hit": hit, "ok": ok}).groupby("m"):
            months[f"{symbol} {m}"] = round(float(g.hit.sum() / max(g.ok.sum(), 1) / alert), 3)
    ratio = sum(h for h, _ in rates) / sum(n for _, n in rates) / alert
    return {"alert_share_over_level": round(float(ratio), 3), "episodes_per_day": round(float(n_episodes / days), 3), "scored_share": round(float(days / total), 4),
            "distance": round(float(np.mean(np.abs(np.log(np.maximum(list(months.values()), 1e-3))))), 4), "months": months}


def alert_recall(history, levels, days, events):
    """Share of events with an ALERT (or WATCH) state, as the live service would show it."""
    grace, out = config.load("models")["evaluation"]["grace_minutes"], {}
    path = {s: pd.Series(level_path(t["p"].to_numpy(), levels["alert"], levels["adaptive"]), index=t["date"].to_numpy()) for s, t in history.tables.items()}
    for v, scored in days.items():
        out[v] = {}
        margin = {k: history.day_with_past(*k, s) / path[k[0]].loc[k[1]].to_numpy() for k, s in scored.items()}      # <= 1 means ALERT
        for state, factor in (("ALERT", 1.0), ("WATCH or ALERT", levels["watch"] / levels["alert"])):
            found, _ = evaluate.detected(events[v], {k: -m for k, m in margin.items()}, -factor - 1e-12, grace)
            out[v][state] = round(float(found.mean()), 3)
    return out


def save_scores(history):
    """Scored minutes for the later stages and the user interface."""
    out = paths.data_dir() / "scores"
    out.mkdir(parents=True, exist_ok=True)
    for s, t in history.period().items():
        t.drop(columns="date").astype({c: "float32" for c in t.columns if c not in ("ts_utc", "date", "p")}).to_parquet(out / f"{s}_{history.first}_{history.last}.parquet", index=False)


# ------------------------------------------------------------------ TEST, once
def cmd_test(a):
    frozen = read_json(folder(), "frozen.json")
    if frozen["settings"] != settings():
        raise ValueError("the frozen score belongs to other settings: TEST stays closed")
    if not (folder() / "result_test.json").exists():
        if not (folder() / "refresh.json").exists():
            raise ValueError("protocol M4 is not decided yet (`score refresh`): TEST stays closed")
        if read_json(folder(), "refresh.json")["adopted"]:
            raise ValueError("the refreshed score was adopted: TEST needs the models of its own months, TEST stays closed")
    if (folder() / "result_test.json").exists():
        print("TEST was opened before. This is the stored result; it is not computed again.\n")
        print(markdown(frozen, read_json(folder(), "result_test.json")))
        return 0
    period, det = config.load("splits")["splits"]["TEST"], Detectors()
    rank = {n: TailRank(**r) for n, r in frozen["rank"].items()}
    chosen = Fusion.from_dict(frozen["fusion"])
    fused = lambda t: chosen({n: rank[n](t[n]) for n in chosen.inputs})
    scored, events, z = injected_test_days(det)
    history = History(det, period["start"], period["end"])
    history.add_fused(fused)
    n_days = sum(len(t) for t in history.period().values()) / 1440
    out, found = {"opened": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "settings": settings(), "libraries": libraries(), "clean_symbol_days": round(n_days),
                  "events": {v: len(e) for v, e in events.items()}, "detectors": {}}, {}
    for n in ("fused", *SINGLE, *RULES):
        value = fused if n == "fused" else (lambda t, n=n: t[n])
        clean, at = history.days(n)
        r = {v: recall(clean, at, n_days, {k: np.asarray(value(t)) for k, t in scored[v].items()}, events[v]) for v in events}
        found[n] = {v: x[0] for v, x in r.items()}
        out["detectors"][n] = {v: describe(*r[v], events[v]) for v in events}
    best = max(RULES, key=lambda n: found[n]["A"].mean())
    d1, ci1 = compare(found["fused"]["A"], found[best]["A"], events["A"]["date"])
    d2, ci2 = compare(found["fused"]["A"], found["xgboost"]["A"], events["A"]["date"])
    drop = float(found["fused"]["A"].mean() - found["fused"]["B"].mean())
    rows = unseen_on_test(det, frozen, rank, history, scored["A"], z, events["A"], n_days, {n: found[n]["A"] for n in RULES})
    levels = frozen["levels"]
    b = burden(history, period["start"], period["end"], levels["alert"], levels["adaptive"])
    inside = [0.7 <= x <= 1.3 for x in b["months"].values()]
    out |= {"H-S1": {"best_rule": best, "difference": d1, "ci95": ci1, "pass": ci1[0] > 0}, "H-S2": {"difference": d2, "ci95": ci2, "pass": ci2[0] > -0.05},
            "H-S8": rows,
            "H-S3": {"A_minus_B": round(drop, 3), "pass": drop <= 0.10}, "H-S6": {"alert_share_over_level": b["alert_share_over_level"], "pass": 0.7 <= b["alert_share_over_level"] <= 1.3},
            "H-S7": {"months_inside": sum(inside), "months": len(inside), "pass": sum(inside) >= 0.8 * len(inside)}, "burden": b,
            "burden_fixed_level": burden(history, period["start"], period["end"], levels["alert"], adaptive=False),
            "alert_recall": alert_recall(history, levels, {v: {k: np.asarray(fused(t)) for k, t in x.items()} for v, x in scored.items()}, events)}
    write_json(folder(), "result_test.json", out)
    save_scores(history)
    det.store.clear()
    print(markdown(frozen, out))
    return 0


def unseen_on_test(det, frozen, rank, history, scored, z, events, n_days, rules):
    """H-S8: every family of TEST scored by models that never saw it, at the same number of false episodes."""
    rows, family = {}, events["family"].to_numpy()
    for x, saved in frozen["left_out"].items():
        models = det.without(x)
        other = {n: (models[n], TailRank(**r)) for n, r in saved["rank"].items()}
        f = Fusion.from_dict(saved["fusion"])
        for s, r in history.ranks_with(rank, other).items():
            history.tables[s]["left_out"] = f(r)
        clean, at = history.days("left_out")
        days = {k: f({**{n: rank[n](t[n]) for n in rank}, **{n: r(score_minutes(m, z[k], det.W)[-1440:]) for n, (m, r) in other.items()}}) for k, t in scored.items()}
        here = family == x
        got, base = float(recall(clean, at, n_days, days, events)[0][here].mean()), max(float(r[here].mean()) for r in rules.values())
        rows[x] = {"unseen": round(got, 3), "best_rule": round(base, 3), "above": got > base}
    for t in history.tables.values():
        t.drop(columns="left_out", inplace=True)
    above = sum(r["above"] for r in rows.values())
    return {"families": rows, "above": above, "pass": above >= 4}


def injected_test_days(det):
    """Features and detector scores of the injected TEST days. They are built here, not before."""
    root, stamp, store = paths.injected_dir(), plan.settings_hash(), str(paths.data_dir() / "barstore_v2")
    out, scored, events, kept = paths.data_dir() / "features" / "test_opened", {}, {}, {}
    for v in ("A", "B"):
        files = [f for f in sorted((root / v / "events").glob("*.parquet")) if features.split_of(np.array([f.stem.split("_")[1]]))[0] == "TEST"]
        if not files:
            raise FileNotFoundError("no injected TEST days: run the S2 cell first")
        scored[v], events[v] = {}, pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        z = {}
        for f in files:
            symbol, date = f.stem.split("_")
            if not features.is_current(f, synth_config=stamp):
                raise FileNotFoundError(f"{f.name} was built with older synth settings")
            features.build_injected_day(store, root, out, stamp, v, symbol, date)
            day = pd.Timestamp(date, tz="UTC")
            before = pd.read_parquet(paths.data_dir() / "features" / f"{symbol}.parquet", filters=[("ts_utc", ">=", day - pd.Timedelta(days=1)), ("ts_utc", "<", day)])      # the real day before, for long stretches
            z[(symbol, date)] = pd.concat([before, pd.read_parquet(out / "injected" / v / f.name)])[feature_names()].to_numpy(np.float32)
        joined = det.score(lambda m: np.concatenate([score_minutes(m, x, det.W)[-1440:] for x in z.values()]))
        for k, key in enumerate(z):
            scored[v][key] = {n: s[k * 1440:(k + 1) * 1440] for n, s in joined.items()}
        kept[v] = z
    return scored, events, kept["A"]


# ------------------------------------------------------------------ report and pack
def markdown(r, test):
    word = lambda p: "passed" if p else "**FAILED**"
    ci = lambda c: f"[{c[0]:+.3f}, {c[1]:+.3f}]"
    lines = ["# S4 Integrity Score (protocol S4)", "", f"Settings {r['settings'][:12]}. Libraries: " + ", ".join(f"{k} {v}" for k, v in r["libraries"].items()) + ".", "",
             "## Choice of the fused score (DEV)", "| Candidate | Channels | Seen families | Unseen families | Real 2019 pumps | Mean |", "|---|---|---|---|---|---|"]
    lines += [f"| {n}{' (chosen)' if n == r['chosen'] else ''} | {' / '.join(' + '.join(c) for c in t['channels'])} | {t['seen']:.3f} | {t['unseen']:.3f} | {t['real_pumps']:.3f} | {t['mean']:.3f} |" for n, t in r["candidates"].items()]
    lines += ["", "Unseen = average over the families, each scored by models that never saw it. Several channels: each can raise an alert alone, all share the same budget.", "",
              "## All detectors at 2 false episodes per symbol-day (DEV)", "| Detector | Recall A (95% CI) | Recall B | at 1 / 4 per day | Real 2019 pumps | Chance |", "|---|---|---|---|---|---|"]
    lines += [f"| {n} | {v['A']['recall']:.3f} [{v['A']['ci95'][0]:.3f}, {v['A']['ci95'][1]:.3f}] | {v['B']['recall']:.3f} | {v['recall_by_budget']['1']:.3f} / {v['recall_by_budget']['4']:.3f} | {v['pumps']['recall']:.3f} | {v['pumps']['chance']:.3f} |" for n, v in r["detectors"].items()]
    fam = list(r["detectors"]["fused"]["A"]["by_family"])
    table = lambda ds: ["| Detector | " + " | ".join(fam) + " |", "|---" * (len(fam) + 1) + "|"] + [f"| {n} | " + " | ".join(f"{v['A']['by_family'][f]:.2f}" for f in fam) + " |" for n, v in ds.items()]
    lines += ["", "### By family (A)", *table(r["detectors"]), "", "## H-S4: families never shown (DEV)", "| Family | Fused, unseen | Fused, seen | Best simple rule |", "|---|---|---|---|"]
    lines += [f"| {f} | {v['unseen']:.2f} | {v['seen']:.2f} | {v['best_rule']:.2f} |" for f, v in r["H-S4"]["families"].items()]
    h, l = r["H-S5"], r["levels"]
    lines += ["", f"H-S4: above the best simple rule in {r['H-S4']['above']} of {len(fam)} families: {word(r['H-S4']['pass'])}",
              f"H-S5: real 2019 pumps {h['recall']:.3f} against price only {h['price_only']:.3f}, minus chance {ci(h['above_chance_ci95'])}: {word(h['pass'])}",
              *[f"{k}: {what}, all events: {r[k]['with']:.3f} against {r[k]['without']:.3f}, difference {ci(r[k]['ci95'])}: {word(r[k]['pass'])}"
                for k, what in ADDED], "",
              "## Levels (CAL, untouched real days)", f"ALERT p <= {l['alert']}, WATCH p <= {l['watch']}, {'adaptive (ACI)' if l['adaptive'] else 'fixed'} level.", "",
              "| Level | ALERT minutes / level | Episodes per symbol-day | Monthly distance |", "|---|---|---|---|"]
    lines += [f"| {n} | {l[k]['alert_share_over_level']:.2f} | {l[k]['episodes_per_day']:.2f} | {l[k]['distance']:.3f} |" for n, k in (("fixed", "CAL_fixed"), ("adaptive", "CAL_adaptive"))]
    a, s = r["dev_alert_recall"], r["spot"]
    lines += ["", f"DEV events that reach ALERT: {a['A']['ALERT']:.3f} (A), {a['B']['ALERT']:.3f} (B); WATCH or ALERT: {a['A']['WATCH or ALERT']:.3f}, {a['B']['WATCH or ALERT']:.3f}.",
              f"Cross-check with SPOT on CAL: ALERT share ours {s['share_ours']:.4f}, SPOT {s['share_spot']:.4f}; minutes flagged by both, of those flagged by either: {s['both_of_either']:.2f}."]
    if test is None:
        return "\n".join(lines + ["", "TEST has not been opened."]) + "\n"
    t = test
    lines += ["", f"# TEST (opened once, {t['opened']})", f"{t['clean_symbol_days']} untouched symbol-days, {t['events']['A']} events per version.", "",
              "| Detector | Recall A (95% CI) | Recall B | Median delay, min |", "|---|---|---|---|"]
    lines += [f"| {n} | {v['A']['recall']:.3f} [{v['A']['ci95'][0]:.3f}, {v['A']['ci95'][1]:.3f}] | {v['B']['recall']:.3f} | {v['A']['median_delay']} |" for n, v in t["detectors"].items()]
    b, fixed = t["burden"], t["burden_fixed_level"]
    lines += ["", "### By family (A)", *table(t["detectors"]), "", "### Families never shown (TEST)", "| Family | Fused, unseen | Best simple rule |", "|---|---|---|",
              *[f"| {f} | {v['unseen']:.2f} | {v['best_rule']:.2f} |" for f, v in t["H-S8"]["families"].items()], "", "| ID | Measured | Verdict |", "|---|---|---|",
              f"| H-S1 | {t['H-S1']['difference']:+.3f} {ci(t['H-S1']['ci95'])} against {t['H-S1']['best_rule']} | {word(t['H-S1']['pass'])} |",
              f"| H-S2 | {t['H-S2']['difference']:+.3f} {ci(t['H-S2']['ci95'])} against xgboost | {word(t['H-S2']['pass'])} |",
              f"| H-S3 | recall A - B = {t['H-S3']['A_minus_B']:+.3f} | {word(t['H-S3']['pass'])} |",
              f"| H-S8 | above the best simple rule in {t['H-S8']['above']} of {len(fam)} unseen families | {word(t['H-S8']['pass'])} |",
              f"| H-S6 | ALERT minutes are {b['alert_share_over_level']:.2f} times the level, {b['episodes_per_day']:.2f} episodes per symbol-day | {word(t['H-S6']['pass'])} |",
              f"| H-S7 | {t['H-S7']['months_inside']} of {t['H-S7']['months']} symbol-months inside 0.7 to 1.3 | {word(t['H-S7']['pass'])} |", "",
              f"The same level without adaptation: ALERT minutes {fixed['alert_share_over_level']:.2f} times the level, {fixed['episodes_per_day']:.2f} episodes per symbol-day, "
              f"{sum(0.7 <= x <= 1.3 for x in fixed['months'].values())} of {len(fixed['months'])} symbol-months inside.", "",
              f"Events that reach ALERT: {t['alert_recall']['A']['ALERT']:.3f} (A), {t['alert_recall']['B']['ALERT']:.3f} (B); WATCH or ALERT: {t['alert_recall']['A']['WATCH or ALERT']:.3f}, {t['alert_recall']['B']['WATCH or ALERT']:.3f}."]
    return "\n".join(lines) + "\n"


def stored():
    f = folder() / "result_test.json"
    return read_json(folder(), "frozen.json"), read_json(folder(), "result_test.json") if f.exists() else None


def cmd_report(a):
    text = markdown(*stored())
    (paths.COMPONENT_ROOT / "results" / "S4.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


def cmd_pack(a):
    out, scores = paths.data_dir() / "score_s4.zip", paths.data_dir() / "scores"
    files = sorted(folder().glob("*.json")) + sorted(scores.glob("*.parquet"))
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f"scores/{f.name}" if f.parent == scores else f"models/s4/{f.name}")
    print(f"packed {len(files)} files, {out.stat().st_size / 1e6:.0f} MB: {out}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="c03 score", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["dev", "refresh", "test", "report", "pack"])
    a = ap.parse_args(argv)
    c03_logging.setup()
    from c03.scoring.refreshed import cmd_refresh
    return {"dev": cmd_dev, "refresh": cmd_refresh, "test": cmd_test, "report": cmd_report, "pack": cmd_pack}[a.cmd](a)

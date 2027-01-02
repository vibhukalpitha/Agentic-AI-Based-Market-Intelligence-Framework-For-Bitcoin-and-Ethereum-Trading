"""Tests of explanation, evidence level and similar moments on planted events: python -m c03 evidence dev | test | report (protocol E1).

On TEST every day is judged by the models of its own month, as when TEST was opened. Finished parts are kept, so a stopped run goes on.
"""
import argparse
import logging
import time

import numpy as np
import pandas as pd

from c03.common import config, paths
from c03.common import logging as c03_logging
from c03.common.hashing import sha256_config
from c03.engine import registry
from c03.engine.scorer import MonthScorer
from c03.explain import shapley
from c03.features.trade_features import feature_names
from c03.models import evaluate, refresh
from c03.models.base import read_json, squash, write_json
from c03.scoring import integrity
from c03.similar import index as similar
from c03.uncertainty import evidence

STRETCH = 96
log = logging.getLogger("c03.engine")


def folder():
    return paths.models_dir() / "evidence"


def settings():
    return sha256_config(config.load("evidence"))[:12]


def ci(values, dates):
    return evaluate.bootstrap_days(np.asarray(values, float), dates, config.load("models")["evaluation"]["bootstrap"])


class Planted:
    """Planted days of one split beside the real days they were planted into. scorer: one model version for all days; None: the models of each month. kind: other planted days than the main ones."""

    def __init__(self, split, scorer=None, version="A", kind=None):
        self.scorer, self.names, self.by_month = scorer, feature_names(), {}
        self.days, events, first = {}, [], []
        place = paths.data_dir() / "features" / (f"test_opened/{kind or 'main'}/injected" if split == "TEST" else "injected") / version      # planted TEST days have features only since TEST was opened
        for f in sorted(place.glob("*.parquet")):
            symbol, date = f.stem.split("_")
            s = config.load("splits")["splits"][split]
            if s["start"] <= date <= s["end"]:
                first.append((symbol, date, f))
        if not first:
            raise FileNotFoundError(f"no planted days of {split} in {place}")
        for symbol, date, f in first:
            start = pd.Timestamp(date, tz="UTC")
            real = pd.read_parquet(paths.data_dir() / "features" / f"{symbol}.parquet", filters=[("ts_utc", ">=", start - pd.Timedelta(minutes=200)), ("ts_utc", "<", start + pd.Timedelta(days=1))])[self.names].to_numpy(np.float32)
            t = pd.read_parquet(f)
            z = np.concatenate([real[:200], t[self.names].to_numpy(np.float32)])
            self.days[symbol, date] = {"z": z, "real": real, "score": None, "week": None}
            place = next(p for p in (paths.injected_dir(x) / version / "events" / f.name for x in ((kind,) if kind else (False, True))) if p.exists())
            events.append(pd.read_parquet(place))
        self.events = pd.concat(events, ignore_index=True)

    def scorer_of(self, date):
        if self.scorer:
            return self.scorer
        s = config.load("splits")["splits"]
        month = str(refresh.month_of([date], refresh.months(s["DEV"]["start"], s["TEST"]["end"]))[0])
        if month not in self.by_month:
            self.by_month[month] = MonthScorer(month)
        return self.by_month[month]

    def score(self, week=False):
        """week: also the real days before each planted day by the same models, as the reference of its p-values."""
        t0, before = time.time(), config.load("scoring")["reference_days"]
        for k, ((symbol, date), d) in enumerate(self.days.items(), 1):
            if d["score"] is None:
                d["score"] = self.scorer_of(date).table(d["z"], first=200)
            if week and d["week"] is None:
                start = pd.Timestamp(date, tz="UTC")
                z = pd.read_parquet(paths.data_dir() / "features" / f"{symbol}.parquet", filters=[("ts_utc", ">=", start - pd.Timedelta(minutes=before * 1440 + 200)), ("ts_utc", "<", start)])[self.names].to_numpy(np.float32)
                d["week"] = self.scorer_of(date).table(z)["fused"][-before * 1440:]
            if k % 5 == 0 or k == len(self.days):
                log.info("scored %d of %d planted days, about %.0f minutes left", k, len(self.days), (time.time() - t0) / k * (len(self.days) - k) / 60)
        return self

    def best_minutes(self):
        """The minute with the highest score inside every event, as a row of its day; -1 when nothing was scored."""
        out = np.full(len(self.events), -1)
        for i, e in enumerate(self.events.itertuples()):
            s = self.days[e.symbol, e.date]["score"]["fused"][e.start_minute:e.end_minute]
            if np.isfinite(s).any():
                out[i] = e.start_minute + int(np.nanargmax(s))
        return out

    def window(self, e, minute, minutes=STRETCH):
        return self.days[e.symbol, e.date]["z"][200 + minute + 1 - minutes:201 + minute]


def changed_most(day, e):
    """(group the event changed most, group with the largest z-value)"""
    a, b, cols = day["z"][200 + e.start_minute:200 + e.end_minute], day["real"][200 + e.start_minute:200 + e.end_minute], shapley.columns()
    diff = {g: float(np.nanmean(np.abs(squash(a[:, c]) - squash(b[:, c])))) for g, c in cols.items()}
    large = {g: float(np.nanmax(np.abs(a[:, c]))) + 0.01 * float(np.nanmean(np.abs(a[:, c]))) for g, c in cols.items()}
    return max(diff, key=diff.get), max(large, key=large.get)


def random_transformer(scorer):
    """The sequence transformer with random weights in place of the learned ones, and the trained one: (random score, trained score)."""
    import torch
    from c03.models.sequence import SequenceTransformer
    trained = scorer.detectors["sequence_transformer"][0]
    torch.manual_seed(0)
    fresh = SequenceTransformer(**trained.shape)
    fresh.net.eval()
    return tuple(lambda x, m=m: m.both(x[:, -m.minutes:]).max(axis=1) for m in (fresh, trained))


def test_explanations(planted):
    cfg = config.load("evidence")["explain"]
    at = planted.best_minutes()
    pick = np.flatnonzero(at >= 0)
    if len(pick) > cfg["events"]:
        pick = np.sort(np.random.default_rng(0).choice(pick, cfg["events"], replace=False))
    rows, pairs, t0, top = [], {}, time.time(), lambda c: max(c, key=c.get)
    for k, i in enumerate(pick, 1):
        e = planted.events.iloc[i]
        sc = planted.scorer_of(e.date)
        background = sc.background
        if id(sc) not in pairs:
            pairs[id(sc)] = random_transformer(sc) if "sequence_transformer" in sc.detectors else None
        two = pairs[id(sc)]
        if k % 20 == 0:
            log.info("explained %d of %d events, about %.0f minutes left", k, len(pick), (time.time() - t0) / k * (len(pick) - k) / 60)
        w = planted.window(e, at[i])[-sc.minutes:]
        v = shapley.values(sc.fused, w, background[::2])
        c, again = shapley.shapley(v), shapley.shapley(shapley.values(sc.fused, w, background[1::2]))
        groups = max(v, key=len)
        drop = {g: v[groups] - v[tuple(h for h in groups if h != g)] for g in groups}
        truth, largest = changed_most(planted.days[e.symbol, e.date], e)
        named = top(c)
        row = {"date": e.date, "family": e.family, "truth": truth, "named": named, "largest_z": largest, "again": top(again), "drop": drop[named] - np.mean([d for g, d in drop.items() if g != named])}
        if two:
            row["random"], row["trained"] = (top(shapley.shapley(shapley.values(f, w, background[::4]))) for f in two)
        rows.append(row)
    t = pd.DataFrame(rows)
    usual = t["truth"].mode()[0]
    right = (t["named"] == t["truth"]).to_numpy(float)
    x1, x2 = ci(right - (t["truth"] == usual), t["date"]), ci(t["drop"], t["date"])
    out = {"events": len(t), "H-X1": {"right": round(float(right.mean()), 3), "most_frequent_group": usual, "always_naming_it": round(float((t["truth"] == usual).mean()), 3), "largest_z": round(float((t["largest_z"] == t["truth"]).mean()), 3), "difference_ci95": x1, "pass": x1[0] > 0},
           "H-X2": {"extra_drop": round(float(t["drop"].mean()), 3), "ci95": x2, "pass": x2[0] > 0},
           "H-X3": {"same": round(float((t["named"] == t["again"]).mean()), 3), "pass": bool((t["named"] == t["again"]).mean() >= 0.9)},
           "right_by_family": {f: round(float(x), 3) for f, x in pd.Series(right).groupby(t["family"]).mean().items()}}
    if two:
        same = float((t["random"] == t["trained"]).mean())
        out["H-X4"] = {"same_with_random_weights": round(same, 3), "pass": same <= 0.6}
    return out


def past_scores(symbol):
    """All scored real minutes of a coin with the ALERT level of that moment."""
    parts = []
    for f in sorted((paths.data_dir() / "scores").glob(f"{symbol}_*.parquet")):
        t = pd.read_parquet(f, columns=["ts_utc", "fused", "p"])
        levels = integrity.active()["levels"]
        parts.append(t.assign(alert=integrity.level_path(t["p"].to_numpy(), levels["alert"], levels["adaptive"])))
    if not parts:
        raise FileNotFoundError(f"no scores of {symbol}: run `python -m c03 score` first")
    return pd.concat(parts, ignore_index=True).drop_duplicates("ts_utc").sort_values("ts_utc", ignore_index=True)


def planted_states(planted, real=None):
    """Every planted day that can be judged: (coin, date, its table, p-values, states)."""
    week, levels, real = config.load("scoring")["reference_days"] * 1440, integrity.active()["levels"], real or {s: past_scores(s) for s in config.load("data")["symbols"]}
    for (symbol, date), d in planted.days.items():
        t, start = real[symbol], pd.Timestamp(date, tz="UTC")
        at = np.searchsorted(t["ts_utc"], start)
        before = t["fused"].to_numpy()[max(at - week, 0):at] if d["week"] is None else d["week"]
        p = integrity.p_values(np.r_[before, d["score"]["fused"]])[-1440:]
        alert = t["alert"].to_numpy()[at:at + 1440]
        if len(alert) < 1440 or np.isnan(p).all():
            continue
        yield symbol, date, d, p, integrity.states(p, alert, alert * levels["watch"] / levels["alert"])


def test_levels(planted):
    """H-U1 on the planted days: every episode with its evidence level, and whether it touches an event."""
    sc, rows, grace = config.load("scoring"), [], config.load("models")["evaluation"]["grace_minutes"]
    for symbol, date, d, p, state in planted_states(planted):
        ranks = {n: d["score"][n] for n in planted.scorer_of(date).fusion.inputs}
        level = evidence.level(evidence.checks(p, state, ranks, ~np.isnan(d["score"]["fused"])))
        inside = np.zeros(1440, bool)
        for e in planted.events[(planted.events["symbol"] == symbol) & (planted.events["date"] == date)].itertuples():
            inside[e.start_minute:e.end_minute + grace] = True
        for a, b in integrity.episodes(state == "ALERT", sc["episode_gap_minutes"]):
            rows.append({"date": date, "level": evidence.highest(level[a:b + 1]), "right": bool(inside[a:b + 1].any())})
    t = pd.DataFrame(rows, columns=["date", "level", "right"])
    share = {n: (round(float(g["right"].mean()), 3) if len(g) else None) for n in evidence.LEVELS for g in [t[t["level"] == n]]}
    out = {"episodes": {n: int((t["level"] == n).sum()) for n in evidence.LEVELS}, "share_right": share}
    if share["STRONG"] is None or share["LIMITED"] is None:
        return out | {"H-U1": {"difference_ci95": None, "pass": False}}
    days, rng = t["date"].unique(), np.random.default_rng(0)
    g = {n: t[t["level"] == n].groupby("date")["right"].agg(["sum", "size"]).reindex(days, fill_value=0).to_numpy(float) for n in ("STRONG", "LIMITED")}
    draw = rng.integers(0, len(days), (config.load("models")["evaluation"]["bootstrap"], len(days)))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = {n: x[draw, 0].sum(axis=1) / x[draw, 1].sum(axis=1) for n, x in g.items()}
    limits = [round(float(q), 3) for q in np.nanquantile(mean["STRONG"] - mean["LIMITED"], [0.025, 0.975])]
    middle = share["MODERATE"] is None or share["MODERATE"] >= share["LIMITED"]
    return out | {"H-U1": {"difference_ci95": limits, "pass": bool(limits[0] > 0 and middle)}}


def test_similar(planted, library, sc):
    """H-C1. library: planted TRAIN days; sc: the models that describe the stretches."""
    cfg, rng = config.load("evidence")["similar"], np.random.default_rng(0)
    asks, answers = planted.best_minutes(), library.events["end_minute"].to_numpy() - 1                     # the library shows every event to its end
    windows = lambda p, at: np.stack([p.window(e, m) for e, m in zip(p.events.itertuples(), at) if m >= 0])
    answers = np.array([m if np.isfinite(library.window(e, m)).all() else -1 for e, m in zip(library.events.itertuples(), answers)])
    ask, known = windows(planted, asks), windows(library, answers)
    normal = normal_stretches(cfg["normal_stretches"], rng)
    x = np.concatenate([known, normal])
    family = np.r_[library.events["family"].to_numpy(object)[answers >= 0], np.full(len(normal), "", object)]
    wanted, dates = planted.events["family"].to_numpy(object)[asks >= 0], planted.events["date"].to_numpy()[asks >= 0]

    def precision(vector):
        i = similar.Index(vector(x), np.zeros(len(x)), np.zeros(len(x)))
        near = np.argsort(-(i.v @ i._scaled(vector(ask)).T), axis=0)[: cfg["k"]]
        return (family[near] == wanted[None]).mean(axis=0)
    plain = precision(similar.plain_vector)
    out = {"asked": len(ask), "library": len(x), "k": cfg["k"], "plain": round(float(plain.mean()), 3), "random": round(float(np.mean([(family == f).mean() for f in wanted])), 4)}
    if "sequence_transformer" not in sc.detectors:
        return out | {"H-C1": {"learned": None, "difference_ci95": None, "pass": False}}
    learned = precision(lambda w: similar.learned_vector(sc, w))
    limits = ci(learned - plain, dates)
    return out | {"H-C1": {"learned": round(float(learned.mean()), 3), "difference_ci95": limits, "pass": limits[0] > 0,
                           "by_family": {f: [round(float(plain[wanted == f].mean()), 3), round(float(learned[wanted == f].mean()), 3)] for f in sorted(set(wanted))}}}


def normal_stretches(n, rng):
    s, parts, symbols = config.load("splits")["splits"]["TRAIN"], [], config.load("data")["symbols"]
    for symbol in symbols:
        t = pd.read_parquet(paths.data_dir() / "features" / f"{symbol}.parquet", filters=[("ts_utc", ">=", pd.Timestamp(s["start"], tz="UTC")), ("ts_utc", "<", pd.Timestamp(s["end"], tz="UTC") + pd.Timedelta(days=1))])
        z = t[feature_names()].to_numpy(np.float32)
        bad = np.r_[0, np.cumsum(np.isnan(z).any(axis=1))]
        ends = np.arange(STRETCH - 1, len(z))
        ends = ends[bad[ends + 1] == bad[ends - STRETCH + 1]]
        ends = rng.choice(ends, min(n // len(symbols), len(ends)), replace=False)
        parts.append(z[ends[:, None] + np.arange(1 - STRETCH, 1)])
    return np.concatenate(parts)


def run_split(split):
    monthly = split == "TEST" and bool(integrity.active().get("adopted"))
    planted = Planted(split, None if monthly else registry.current())
    name = "the models of each month" if monthly else planted.scorer.about["version"]
    r = {"split": split, "settings": settings(), "model_version": name}
    keep = f"part_{split.lower()}.json"
    if (folder() / keep).exists() and {k: read_json(folder(), keep).get(k) for k in r} == r:
        r = read_json(folder(), keep)
    planted.score(week=not monthly)                                      # the stored scores of TEST come from the same months; those of DEV do not come from the released version
    describe = planted.scorer_of(config.load("splits")["splits"][split]["start"])                                       # on TEST: models that have seen no day of TEST
    for part, measure in (("explanations", lambda: test_explanations(planted)), ("evidence", lambda: test_levels(planted)), ("similar", lambda: test_similar(planted, Planted("TRAIN", describe), describe))):
        if part not in r:
            r[part] = measure()
            write_json(folder(), keep, r)
            log.info("%s of %s are measured", part, split)
    write_json(folder(), f"result_{split.lower()}.json", r)
    (folder() / keep).unlink()
    return r


def markdown(r):
    word, x, u, c = lambda h: "passed" if h["pass"] else "**FAILED**", r["explanations"], r["evidence"], r["similar"]
    h = x["H-X1"]
    lines = [f"### {r['split']}, model version {r['model_version']}", "", f"- H-X1 {word(h)}: right group in {h['right']:.0%} of {x['events']} events; always naming {h['most_frequent_group']}: {h['always_naming_it']:.0%}; largest z-value: {h['largest_z']:.0%}; difference 95% {h['difference_ci95']}",
             f"- H-X2 {word(x['H-X2'])}: extra fall of the score {x['H-X2']['extra_drop']} {x['H-X2']['ci95']}", f"- H-X3 {word(x['H-X3'])}: same group with other normal stretches in {x['H-X3']['same']:.0%}"]
    if "H-X4" in x:
        lines.append(f"- H-X4 {word(x['H-X4'])}: same group with random weights in {x['H-X4']['same_with_random_weights']:.0%}")
    lines += [f"- H-U1 {word(u['H-U1'])}: right alerts {u['share_right']}, episodes {u['episodes']}, STRONG minus LIMITED {u['H-U1']['difference_ci95']}",
              f"- H-C1 {word(c['H-C1'])}: precision of the {c['k']} nearest: learned {c['H-C1']['learned']}, without learning {c['plain']}, random {c['random']}, difference {c['H-C1']['difference_ci95']}", ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="c03 evidence")
    ap.add_argument("cmd", choices=["dev", "test", "report"])
    a = ap.parse_args(argv)
    c03_logging.setup()
    try:
        if a.cmd == "test" and not (integrity.folder() / "result_test.json").exists():
            raise ValueError("the score was not opened on TEST yet: TEST stays closed")
        if a.cmd == "test" and not (folder() / "result_dev.json").exists():
            raise ValueError("run `python -m c03 evidence dev` first")
        if a.cmd == "test" and read_json(folder(), "result_dev.json")["settings"] != settings():
            raise ValueError("the evidence settings changed after DEV")
        if a.cmd != "report" and not (a.cmd == "test" and (folder() / "result_test.json").exists()):
            run_split(a.cmd.upper())
    except ValueError as e:
        print(f"error: {e}")
        return 1
    found = [read_json(folder(), f"result_{s}.json") for s in ("dev", "test") if (folder() / f"result_{s}.json").exists()]
    if not found:
        raise FileNotFoundError("no evidence result yet: run `python -m c03 evidence dev`")
    print("\n".join(markdown(r) for r in found))
    return 0

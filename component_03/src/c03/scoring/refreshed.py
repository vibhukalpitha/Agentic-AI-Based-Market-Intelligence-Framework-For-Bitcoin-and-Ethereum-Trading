"""Protocol M4 on DEV: every minute is scored by the models of its own month, which have only seen earlier minutes."""
import logging

import numpy as np
import pandas as pd

from c03.common import config
from c03.models import evaluate, refresh, scan
from c03.models.base import read_json, write_json
from c03.scoring import run
from c03.scoring.fusion import TailRank
from c03.scoring.saved import Saved, fingerprint

log = logging.getLogger("c03.scoring")
NAMES = ("autoencoder", "xgboost", "sequence_known", "sequence_unknown", "comovement", "feature_graph", "feature_graph_no_edges", "scan")


class Month(run.Detectors):
    """The detectors of one month, with their ranks among the normal minutes they were refreshed with."""

    def __init__(self, month, dev, store, names=NAMES):
        self.month, self.W, self.store, self.dev = month, dev.det.W, store, dev
        self.models = {n: self.stored(n, refresh.seeds(n)) for n in refresh.MAIN if n in names}
        if any(n in names for n in run.LONG):
            self.models |= self.sequence(refresh.seeds("sequence_transformer"))
        if "scan" in names:
            self.models["scan"] = [scan.load(month)]
        rng, self.recent = np.random.default_rng([int(month.replace("-", "")), 43]), refresh.Recent(month)
        self.new = self.recent.ends(config.load("unseen")["sequence_transformer"]["minutes"])
        self.old = np.sort(rng.choice(dev.ref, min(len(self.new), len(dev.ref)), replace=False))
        self.rank, self.usual = self.ranks_of(self.models)

    def saved(self, name, seed, left_out=None):
        return refresh.load(self.month, name, seed, left_out), fingerprint(refresh.folder(self.month, name, seed, left_out))

    def stored(self, name, seeds, left_out=None):
        return [Saved(m, mark, self.store) for m, mark in (self.saved(name, s, left_out) for s in seeds)]

    def sequence(self, seeds, left_out=None):
        long = [self.saved("sequence_transformer", s, left_out) for s in seeds]
        return {n: [Saved(m.job(j), mark, self.store) for m, mark in long] for n, j in run.LONG.items()}

    def ranks_of(self, models):
        """(tail ranks, ranks of the normal minutes themselves). Normal minutes: half TRAIN, half the days just before the month."""
        rank, usual = {}, {}
        for n, seeds in models.items():
            minutes = seeds[0].minutes or self.W
            s = np.r_[np.mean([self.dev.run.score(m, self.old, self.W) for m in seeds], axis=0),
                                        np.mean([self.score_recent(m, minutes) for m in seeds], axis=0)]
            rank[n] = TailRank.fit(s)
            usual[n] = rank[n](s)
        return rank, usual

    def score_recent(self, model, minutes, part=16_384):
        return np.concatenate([model.score(self.recent.windows(self.new[k:k + part], minutes)) for k in range(0, len(self.new), part)])

    def rows(self, rows, models=None, rank=None):
        """{name: rank} of rows of the DEV table."""
        return {n: (rank or self.rank)[n](np.mean([self.dev.run.score(m, rows, self.W) for m in seeds], axis=0)) for n, seeds in (models or self.models).items()}

    def without(self, family):
        """(detectors that never saw `family`, their tail ranks, ranks of the normal minutes)"""
        models = {"xgboost": self.stored("xgboost", refresh.seeds("xgboost")[:1], family), **self.sequence(refresh.seeds("sequence_transformer")[:1], family)}
        return models, *self.ranks_of(models)


class RefreshedDev(run.Dev):
    """The rows of the DEV evaluation, ranked month by month. After them every array holds the normal minutes of all months (for a second channel)."""

    def __init__(self, detectors):
        super().__init__(detectors, score=False)
        self.all = np.unique(np.r_[self.run.dev_clean, self.rows["A"], self.rows["B"]])
        s = config.load("splits")["splits"]["DEV"]
        self.months = refresh.months(s["start"], s["end"])
        self.month_of = refresh.month_of(self.data.info["date"].to_numpy()[self.all], self.months)
        self.ranks, self.usual = {n: np.full(len(self.all), np.nan) for n in NAMES}, {n: [] for n in NAMES}
        self.left_out = {f: {} for f in sorted(self.run.events["A"]["family"].unique())}
        self.usual_left_out = {f: {} for f in self.left_out}

    def at_ref(self, ranks):
        return {n: r[len(self.all):] for n, r in ranks.items()}

    def add(self, month):
        here = np.flatnonzero(self.month_of == month.month)
        for n, r in month.rows(self.all[here]).items():
            self.ranks[n][here] = r
            self.usual[n].append(month.usual[n])
        for f, out in self.left_out.items():
            models, rank, usual = month.without(f)
            for n, r in month.rows(self.all[here], models, rank).items():
                out.setdefault(n, np.full(len(self.all), np.nan))[here] = r
                self.usual_left_out[f].setdefault(n, []).append(usual[n])

    def finish(self):
        """All months are in: put the normal minutes behind the rows."""
        self.ranks = {n: np.concatenate([r, *self.usual[n]]) for n, r in self.ranks.items()}
        self.left_out = {f: {n: np.concatenate([r, *self.usual_left_out[f][n]]) for n, r in out.items()} for f, out in self.left_out.items()}

    def families(self):
        return {f: {**self.ranks, **out} for f, out in self.left_out.items()}


def cmd_refresh(a):
    if run.is_opened():
        raise ValueError("TEST was already opened: the frozen score cannot be changed any more")
    static, cfg, s = read_json(run.folder(), "frozen.json"), config.load("refresh"), config.load("splits")["splits"]
    if static["settings"] != run.settings():
        raise ValueError("run `score dev` first: the stored score belongs to other settings")
    done = run.folder() / "refresh.json"
    if done.exists() and (read_json(run.folder(), "refresh.json")["settings"], read_json(run.folder(), "refresh.json")["refresh"]) == (run.settings(), refresh.settings()):
        print(markdown(read_json(run.folder(), "refresh.json")))                # finished before
        return 0
    det = run.Detectors()
    dev = RefreshedDev(det)
    every = refresh.months(s["DEV"]["start"], s["CAL"]["end"])
    parts, pumps = {}, None                                    # {(symbol, month): (positions, ranks)} of the real minutes

    tables = {x: run.History.read(x, s["DEV"]["start"], s["CAL"]["end"]) for x in config.load("data")["symbols"]}
    month_of = {x: refresh.month_of(times.dt.strftime("%Y-%m-%d"), every) for x, (times, _) in tables.items()}
    for name in every:
        month = Month(name, dev, det.store)
        if name in dev.months:
            dev.add(month)
        if name == dev.months[-1]:
            pumps = run.Pumps(month, month.rank)               # the pumps of 2019 with the last models of DEV
        for symbol, (times, z) in tables.items():
            at = np.flatnonzero(month_of[symbol] == name)      # the week before DEV goes with the first month
            lo = max(at[0] - 200, 0)                           # minutes the first windows look back to
            scores = month.score(lambda m: run.score_minutes(m, z[lo:at[-1] + 1], month.W)[at[0] - lo:])
            parts[symbol, name] = at, {n: month.rank[n](v) for n, v in scores.items()}
        log.info("%s is scored", name)

    dev.finish()
    names = cfg["candidates"] + config.load("scoring")["refresh_also"]
    candidates = {n: c for n, c in config.load("scoring")["candidates"].items() if n in names}
    table, fusions, new_kinds, best = run.choose(dev, pumps, dev.families(), candidates)
    chosen, events, before = fusions[best], dev.run.events, static["candidates"][best]
    gain, loss = table[best]["mean"] - before["mean"], before["real_pumps"] - table[best]["real_pumps"]
    out = {"protocol": "M4", "settings": static["settings"], "refresh": refresh.settings(), "candidates": table, "before": {n: static["candidates"][n] for n in table}, "chosen": best,
           "gain": round(gain, 4), "pump_loss": round(loss, 3), "adopted": bool(gain >= cfg["adopt"]["min_gain"] and loss <= cfg["adopt"]["max_pump_loss"])}

    family, fused = events["A"]["family"].to_numpy(), chosen(dev.ranks)
    columns = {"fused": (fused, chosen(pumps.ranks)), **{n: (dev.ranks[n], pumps.ranks[n]) for n in NAMES}}
    found = {n: dev.recall(d) for n, (d, _) in columns.items()}
    out["detectors"] = {n: {"A": run.describe(*found[n], events["A"]), "B": run.describe(*dev.recall(d, "B"), events["B"]), "pumps": round(float(pumps.measure(p)[0].mean()), 3)} for n, (d, p) in columns.items()}
    out |= run.graph_and_scan(new_kinds, {n: f[0] for n, f in found.items()}, events["A"]["date"])
    rows = {f: {"unseen": table[best]["unseen_by_family"][f], "best_rule": static["H-S4"]["families"][f]["best_rule"],
                "above": round(float(new_kinds[best][family == f].mean()), 3) > static["H-S4"]["families"][f]["best_rule"]} for f in dev.left_out}
    out["H-S4"] = {"families": rows, "above": sum(r["above"] for r in rows.values()), "pass": sum(r["above"] for r in rows.values()) >= 4}

    def ranks_of_history(symbol, times, z):
        table = {n: np.full(len(times), np.nan) for n in NAMES}
        for (x, _), (at, ranks) in parts.items():
            if x == symbol:
                for n in NAMES:
                    table[n][at] = ranks[n]
        return table

    history = run.History(det, s["DEV"]["start"], s["CAL"]["end"], score=ranks_of_history)
    history.add_fused(lambda t: chosen({n: t[n] for n in chosen.inputs}))
    run.set_levels(out, history, dev, fused)
    write_json(run.folder(), "refresh.json", out)
    if out["adopted"]:
        run.save_scores(history)
    det.store.clear()
    print(markdown(out))
    return 0


def markdown(r):
    word = lambda p: "passed" if p else "**FAILED**"
    families = list(r["H-S4"]["families"])
    lines = ["# Refreshed every month (protocol M4, DEV)", "", "| Candidate | Seen | Unseen | Real 2019 pumps | Mean | Mean without refresh | Unseen without refresh |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {n}{' (chosen)' if n == r['chosen'] else ''} | {t['seen']:.3f} | {t['unseen']:.3f} | {t['real_pumps']:.3f} | {t['mean']:.3f} | {r['before'][n]['mean']:.3f} | {r['before'][n]['unseen']:.3f} |" for n, t in r["candidates"].items()]
    lines += ["", f"Refresh: gain {r['gain']:+.3f}, real pumps lost {r['pump_loss']:+.3f}: {'**adopted**' if r['adopted'] else '**not adopted**'}", "",
              "| Family | Unseen, refreshed | Unseen, without refresh | Best simple rule |", "|---|---|---|---|"]
    lines += [f"| {f} | {v['unseen']:.2f} | {r['before'][r['chosen']]['unseen_by_family'][f]:.2f} | {v['best_rule']:.2f} |" for f, v in r["H-S4"]["families"].items()]
    lines += ["", f"H-S4: above the best simple rule in {r['H-S4']['above']} of {len(families)} families: {word(r['H-S4']['pass'])}"]
    lines += [f"{h}: {what}, all events: {r[h]['with']:.3f} against {r[h]['without']:.3f}, difference [{r[h]['ci95'][0]:+.3f}, {r[h]['ci95'][1]:+.3f}]: {word(r[h]['pass'])}"
              for h, what in run.ADDED]
    lines += ["", "| Detector, refreshed | Recall A (95% CI) | Recall B | Real 2019 pumps | " + " | ".join(families) + " |", "|---" * (4 + len(families)) + "|"]
    lines += [f"| {n} | {v['A']['recall']:.3f} [{v['A']['ci95'][0]:.3f}, {v['A']['ci95'][1]:.3f}] | {v['B']['recall']:.3f} | {v['pumps']:.3f} | " + " | ".join(f"{v['A']['by_family'][f]:.2f}" for f in families) + " |" for n, v in r["detectors"].items()]
    l, a = r["levels"], r["dev_alert_recall"]
    lines += ["", f"Levels on CAL: ALERT p <= {l['alert']}, WATCH p <= {l['watch']}, {'adaptive' if l['adaptive'] else 'fixed'}; ALERT episodes per symbol-day {l['CAL_adaptive' if l['adaptive'] else 'CAL_fixed']['episodes_per_day']:.2f}.",
              f"DEV events that reach ALERT: {a['A']['ALERT']:.3f} (A), {a['B']['ALERT']:.3f} (B); WATCH or ALERT: {a['A']['WATCH or ALERT']:.3f}, {a['B']['WATCH or ALERT']:.3f}."]
    return "\n".join(lines) + "\n"

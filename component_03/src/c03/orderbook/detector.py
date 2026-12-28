"""Detectors for spoofing, layering and liquidity pulls (protocol L2, section 4).

  xgboost   the newest second and a summary of the last 10 and 60 seconds
  known     transformer over 240 seconds: does this second belong to one of the planted patterns?
  unknown   the second output of the same transformer: does it not fit the seconds before? Learned from generic disturbances only
  scan      the four statistics of protocol M5; never sees any pattern
Every second is judged once from the side of the bids and once from the side of the asks; the larger score counts.
"""
import logging
import multiprocessing
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from c03.common import config, paths
from c03.common.hashing import sha256_config
from c03.models import torch_tools
from c03.models.base import read_json, write_json
from c03.models.scan import Scan
from c03.models.sequence import SequenceTransformer, squash
from c03.models.xgb import XGBoost
from c03.orderbook import build, features
from c03.orderbook.plant import DAY, PATTERNS, plant_day

log = logging.getLogger("c03.orderbook")
CHOICE = "orderbook_choice.json"
LEARNED = ("xgboost", "known", "unknown", "scan")


def arm():
    """The arm of protocol L2, section 8: named in the settings, or the one that `orderbook choose` kept; None = the detector of round 2."""
    c = config.load("orderbook_detector")
    if c["arm"] or not c["repair"] or not (os.environ.get("C03_DATA_DIR") or os.environ.get("C03_MODELS_DIR")):
        return c["arm"]
    return read_json(paths.models_dir(), CHOICE)["arm"] if (paths.models_dir() / CHOICE).exists() else None


def cfg():
    c, a = config.load("orderbook_detector"), arm()
    if a:
        c["sequence_transformer"] |= c["arms"][a]
    return c


def settings(of_round=False):
    """of_round: of the models all arms share (XGBoost and the scan of round 2)."""
    book, c, a = config.load("orderbook"), config.load("orderbook_detector") if of_round else cfg(), None if of_round else arm()
    own = {k: v for k, v in c.items() if k not in ("status", "candidates", "evaluation", "arm", "arms", "arm_rule") and (k != "repair" or v)}
    if a:
        own["arm"] = {"name": a, "seeds": c["arm_rule"]["seeds"]}
    return sha256_config({"days": build.settings(), "quality": book["quality"], "plant": book["plant"], "detector": own, "scan": config.load("scan"), "xgboost": config.load("models")["xgboost"]})


def place(of_round=False):
    """Every repair round and every arm has its own folder, so the results before it stay."""
    r, a = cfg()["repair"], None if of_round else arm()
    return paths.models_dir() / ((f"orderbook_repair{r['round']}" if r else "orderbook") + (f"_{a}" if a else ""))


def folder(name, seed=0, left_out=None):
    return place(of_round=name != "transformer") / (f"without_{left_out}" if left_out else "main") / f"{name}_s{seed}"


def span():
    """Seconds the transformer looks back over."""
    c = cfg()["sequence_transformer"]
    return c["minutes"] * c["step"]


def pairs(x):
    """[..., seconds, features] -> [..., steps, features of all seconds of a step]."""
    n = cfg()["sequence_transformer"]["step"]
    return x.reshape(*x.shape[:-2], x.shape[-2] // n, n * x.shape[-1])


def ready(f):
    return (f / "manifest.json").exists() and read_json(f, "manifest.json")["settings"] == settings(of_round=not f.name.startswith("transformer"))


def look_back(x):
    """[seconds, features] -> the second itself with mean, largest and smallest value of the last 10 and 60 seconds."""
    t, out = pd.DataFrame(x), [x]
    for n in cfg()["xgboost"]["looks_back"]:
        r = t.rolling(n, min_periods=1)
        out += [r.mean().to_numpy(np.float32), r.max().to_numpy(np.float32), r.min().to_numpy(np.float32)]
    return np.concatenate(out, axis=1)


# ------------------------------------------------------------------ training data
def scored(x):
    """Seconds that count: after the first hour and with a complete book."""
    ok = ~np.isnan(x[0, :, 0])
    ok[: cfg()["warm_up_seconds"]] = False
    return ok


def day_parts(job):
    """Everything the training takes from one TRAIN day: normal seconds and stretches, and the same around planted events."""
    symbol, date, number = job
    c, rng = cfg(), np.random.default_rng([number, 83])
    d, length = c["data"], span()
    table = pd.read_parquet(build.file_of(symbol, date))
    x, _ = features.views(table)
    ok = scored(x)
    whole = np.flatnonzero(np.convolve(ok, np.ones(length), "full")[:DAY] >= length - 0.5)          # the last `length` seconds count
    tab = {"x": [], "y": [], "event": [], "pattern": []}
    seq = {"normal": [], "scan": [], "x": [], "label": [], "pattern": []}

    def rows(back, at, y, event, pattern):
        tab["x"].append(back[at].astype(np.float16))
        tab["y"].append(np.full(len(at), y, np.int8))
        tab["event"].append(np.full(len(at), event))
        tab["pattern"].append(np.full(len(at), pattern))

    stretch = lambda v, ends, n: np.stack([v[e - n + 1:e + 1] for e in ends]).astype(np.float16)
    for side in (0, 1):
        rows(look_back(x[side]), rng.choice(np.flatnonzero(ok), d["normal_seconds"] // 2, replace=False), 0, -1, -1)
        seq["normal"].append(stretch(x[side], rng.choice(whole, d["normal_stretches"] // 2, replace=False), length))
        seq["scan"].append(stretch(x[side], rng.choice(whole, d["scan_seconds"] // 2, replace=False), Scan().minutes))
    for copy in range(1, d["copies"] + 1):
        planted, events = plant_day(table, symbol, date, copy=copy)
        z, _ = features.views(planted)
        good, back = scored(z), [look_back(v) for v in z]
        for k, e in enumerate(events.itertuples()):
            inside, own, kind = np.arange(e.start, e.end), int(e.side == "ask"), PATTERNS.index(e.pattern)
            inside = inside[good[inside]]
            if not len(inside):
                continue
            some = rng.choice(inside, min(len(inside), d["event_seconds"]), replace=False)
            rows(back[own], some, 1, copy * 1000 + k, kind)
            rows(back[1 - own], some[: d["event_seconds"] // 4], 0, -1, kind)                       # the other side of the same event is no event
            centre = int(np.clip(rng.choice(inside), length, DAY - length))
            at = np.arange(centre - length, centre + length)
            hit = ((at >= e.start) & (at < e.end)).astype(np.int8)
            for s in (own, 1 - own):
                seq["x"].append(z[s, at].astype(np.float16)[None])
                seq["label"].append(np.where(good[at], hit if s == own else 0, -1).astype(np.int8)[None])
                seq["pattern"].append([kind])
    tab, seq = ({k: np.concatenate(v) for k, v in p.items()} for p in (tab, seq))
    tab["event"] = np.where(tab["event"] >= 0, tab["event"] + number * 100_000, -1)
    tab["day"] = np.full(len(tab["y"]), number)
    return tab, seq


class Training:
    """All TRAIN days together. Nothing here comes from TUNE or TEST."""

    def __init__(self, workers=2):
        self.days = build.good_days("TRAIN")
        jobs, t0, tabs, seqs = [(s, d, k) for k, (s, d) in enumerate(self.days)], time.time(), [], []
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for k, (tab, seq) in enumerate(pool.map(day_parts, jobs), 1):
                tabs.append(tab)
                seqs.append(seq)
                if k % 10 == 0 or k == len(jobs):
                    log.info("planted into %d of %d TRAIN days, about %.0f minutes left", k, len(jobs), (time.time() - t0) / k * (len(jobs) - k) / 60)
        together = lambda parts, k: np.concatenate([p.pop(k) for p in parts])                       # each part is dropped once it is copied
        self.tab, self.seq = ({k: together(parts, k) for k in list(parts[0])} for parts in (tabs, seqs))
        every = cfg()["validation_every"]
        self.validation = np.isin(self.tab["day"], [k for k, (s, d) in enumerate(self.days) if sorted({d for _, d in self.days}).index(d) % every == every - 1])
        n = len(features.names())
        normal = self.tab["x"][(self.tab["y"] == 0) & (self.tab["pattern"] < 0)][:, :n].astype(np.float32)
        self.mean, self.std = normal.mean(axis=0), normal.std(axis=0) + 1e-3

    def z(self, x):
        return standard(x, self.mean, self.std)

    def table(self, left_out):
        """(rows, labels, weights) for training and for early stopping; a pattern that is left out leaves no row behind."""
        keep = self.tab["pattern"] != (PATTERNS.index(left_out) if left_out else -9)
        y, share = self.tab["y"], cfg()["data"]["positive_share"]
        out = []
        for part in (keep & ~self.validation, keep & self.validation):
            w, events = np.ones(part.sum(), np.float32), pd.Series(self.tab["event"][part])
            hit = y[part] == 1
            each = 1 / events.map(events.value_counts()).to_numpy()[hit]                             # every event weighs the same
            w[hit] = each / each.sum() * (~hit).sum() * share / (1 - share)
            out += [self.tab["x"][part].astype(np.float32), y[part].astype(np.float32), w]
        return out

    def stretches(self, left_out):
        """Rows, labels and index pools for the transformer."""
        length = cfg()["sequence_transformer"]["minutes"]                                           # from here on in steps
        keep = self.seq["pattern"] != (PATTERNS.index(left_out) if left_out else -9)
        normal, events = self.seq["normal"], self.seq["x"][keep]
        flat = lambda v: (lambda p: p.reshape(-1, p.shape[-1]))(pairs(self.z(v)))
        x = np.concatenate([flat(normal), flat(events)])
        hit = self.seq["label"][keep]
        hit = hit.reshape(len(hit), 2 * length, -1)
        label = np.concatenate([np.zeros(len(normal) * length, np.int8), np.where(hit.min(axis=2) < 0, -1, hit.max(axis=2)).ravel()])
        first = len(normal) * length + np.arange(len(events)) * 2 * length
        starts = (first[:, None] + np.arange(0, length + 1, length // 6)).ravel()                    # seven crops of every stretch
        pools = {"normal": np.arange(len(normal))[:, None] * length + np.arange(length), "events": starts[:, None] + np.arange(length)}
        return x, pools, label


def standard(x, mean, std):
    return np.clip(np.nan_to_num((x - mean) / std), -20, 20).astype(np.float32)


# ------------------------------------------------------------------ training
def fit(name, data, seed, left_out):
    if name == "xgboost":
        return XGBoost().fit(*data.table(left_out), seed)
    if name == "scan":
        return Scan().fit(data.z(data.seq["scan"]))
    x, pools, label = data.stretches(left_out)
    return SequenceTransformer().fit_sequences(x, pools, label, np.ones(len(x), np.float32), seed, cfg=cfg()["sequence_transformer"], groups=groups())


def groups():
    """Group of every input number of a step (arm `mixed`): own depth, own largest level, own flow, other side, market."""
    kind = lambda n: 3 if n.startswith("other_") else 4 if not n.startswith("own_") else 0 if "depth" in n else 1 if "largest" in n else 2
    return np.tile([kind(n) for n in features.names()], cfg()["sequence_transformer"]["step"])


def plan():
    """Three seeds of the full models and one model without each pattern."""
    c = cfg()
    seeds, without = c["seeds"], {"xgboost": [0], "transformer": c["arm_rule"]["seeds"] if arm() else [0]}
    return [("scan", 0, None)] + [(n, s, None) for n in ("xgboost", "transformer") for s in seeds] + [(n, s, p) for n in ("xgboost", "transformer") for p in PATTERNS for s in without[n]]


def train_missing(data=None):
    """Train what is not ready. data: the TRAIN days with their planted events; the same for all arms, so it is given back."""
    todo = [m for m in plan() if not ready(folder(*m))]
    log.info("%d of %d models are ready, device %s", len(plan()) - len(todo), len(plan()), torch_tools.device())
    if not todo:
        return data
    data = data or Training()
    log.info("%d TRAIN coin-days, %d planted events, %d seconds for XGBoost, %d stretches with events", len(data.days), len(np.unique(data.tab["event"])) - 1, len(data.tab["y"]), len(data.seq["x"]) // 2)
    for name, seed, left_out in todo:
        t0, f = time.time(), folder(name, seed, left_out)
        shutil.rmtree(f, ignore_errors=True)
        m = fit(name, data, seed, left_out)
        m.save(f)
        np.savez(f / "scale.npz", mean=data.mean, std=data.std)
        write_json(f, "manifest.json", {"detector": name, "seed": seed, "left_out": left_out, "settings": settings(of_round=name != "transformer"), "features": features.names()})
        note = f"{m.booster.num_boosted_rounds()} trees" if name == "xgboost" else f"loss {m.history['known'][0]} -> {m.history['known'][-1]}" if name == "transformer" else ""
        log.info("trained %s seed %d%s in %.0f s %s", name, seed, f" without {left_out}" if left_out else "", time.time() - t0, note)
    return data


def cmd_train(a):
    train_missing()
    return 0


# ------------------------------------------------------------------ scoring
def sequence_scores(model, z):
    """[seconds, 2]: both outputs for every second. The stretches start every 120 seconds of the clock and only their second half is
    used, so a live service that cuts at the same times gets the same numbers. A step is known at its last second and holds until the next."""
    length, step = span(), cfg()["sequence_transformer"]["step"]
    half, out = length // 2, np.full((len(z), 2), np.nan)
    starts = np.arange(0, len(z) - length + 1, half)
    net, dev = model.net, torch_tools.device()
    net.to(dev).eval()
    with torch.no_grad():
        for part in np.array_split(starts, max(len(starts) // 128, 1)):
            x = torch.as_tensor(pairs(np.stack([z[s:s + length] for s in part])), device=dev)
            for s, v in zip(part, net(squash(x))[:, half // step:].float().cpu().numpy()):
                out[s + half:s + length] = np.repeat(v, step, axis=0)
    net.to("cpu")
    return np.concatenate([np.full((step - 1, 2), np.nan), out[: len(out) - step + 1]])


class Models:
    """The full models, or those that never saw one pattern."""

    def __init__(self, left_out=None):
        members = [m for m in plan() if m[2] == left_out and m[0] != "scan"]
        for m in [*members, ("scan", 0, None)]:
            if not ready(folder(*m)):
                raise ValueError(f"{folder(*m)} is missing or was trained with other settings: run `orderbook train`")
        self.trees = [XGBoost.load(folder(*m)) for m in members if m[0] == "xgboost"]
        self.nets = [SequenceTransformer.load(folder(*m)) for m in members if m[0] == "transformer"]
        self.scan = None if left_out else Scan.load(folder("scan"))
        with np.load(folder(*members[0]) / "scale.npz") as f:
            self.mean, self.std = f["mean"], f["std"]

    def score(self, x, back=None):
        """{detector: one score per second}; the mean over the seeds, then the larger of both sides. Without `back` only the transformer."""
        ok, out = scored(x), {}
        z = [standard(v, self.mean, self.std) for v in x]
        if back is not None:
            trees = [np.mean([m.score(b[ok]) for m in self.trees], axis=0) for b in back]
            out["xgboost"] = _spread(np.max(trees, axis=0), ok)
        nets = np.max([np.mean([sequence_scores(m, v) for m in self.nets], axis=0) for v in z], axis=0)
        for k, n in enumerate(("known", "unknown")):
            out[n] = np.where(ok, nets[:, k], np.nan)
        if self.scan and back is not None:
            ends, sides = np.flatnonzero(ok), []
            for v in z:
                windows = np.lib.stride_tricks.sliding_window_view(v, self.scan.minutes, axis=0).transpose(0, 2, 1)
                sides.append(np.concatenate([self.scan.score(windows[e - self.scan.minutes + 1]) for e in np.array_split(ends, len(ends) // 10_000 + 1)]))
            out["scan"] = _spread(np.max(sides, axis=0), ok)
        return out


def _spread(values, ok):
    out = np.full(len(ok), np.nan)
    out[ok] = values
    return out


def score_table(models, table, known=None):
    """All detectors, all rules and the detectors without one pattern for one day. known: stored scores of round 2; then only the transformer is new."""
    x, rules = features.views(table)
    ok, back = scored(x), None if known else [look_back(v) for v in x]
    out = dict(known) if known else {n: np.where(ok, r.max(axis=0), np.nan) for n, r in rules.items()}
    for left_out, m in models.items():
        out |= {f"{n}|{left_out}" if left_out else n: s for n, s in m.score(x, back).items()}
    return {n: s.astype(np.float32) for n, s in out.items()}

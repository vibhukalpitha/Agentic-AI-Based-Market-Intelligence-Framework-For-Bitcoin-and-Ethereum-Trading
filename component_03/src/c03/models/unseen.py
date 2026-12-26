"""Training of protocol M2: detectors that should also find kinds of manipulation nobody showed them.

  sequence_transformer  looks back 96 minutes, two outputs: known patterns and unknown patterns
  xgboost_disturbed     XGBoost on the same generic disturbances, 15-minute window: shows whether the transformer is worth it
"""
import logging
import shutil
import time

import numpy as np
import pandas as pd
import torch

from c03.common import config, paths
from c03.common.hashing import sha256_config
from c03.models import torch_tools, train
from c03.models.base import read_json, write_json
from c03.models.disturb import disturb
from c03.models.sequence import SequenceTransformer
from c03.models.xgb import XGBoost

log = logging.getLogger("c03.models")
CLASSES = {"sequence_transformer": SequenceTransformer, "xgboost_disturbed": XGBoost}


class DisturbedXGBoost(XGBoost):
    name = "xgboost_disturbed"


def folder(name, seed, left_out=None):
    return paths.models_dir() / "m2" / (f"without_{left_out}" if left_out else "main") / f"{name}_s{seed}"


def settings():
    return sha256_config({"m1": train.settings(), "unseen": config.load("unseen")})


def load(name, seed, left_out=None):
    f = folder(name, seed, left_out)
    m = read_json(f, "manifest.json")
    if m["settings"] != settings():
        raise ValueError(f"{f} was trained with other settings: run `models unseen`")
    return CLASSES[name].load(f)


def stretches(data, left_out=None):
    """(pools, label per row, weight per row). A pool holds the newest row of each stretch, or all its rows when a stretch starts in the day before. Of a family that is left out no minute, tail or stretch is used;
    without F1 the small coins are left out completely."""
    cfg, i = config.load("unseen")["sequence_transformer"], data.info
    minutes, version = cfg["minutes"], (i.version == config.load("models")["train_version"]).to_numpy()
    small = (i.version == "real").to_numpy()
    normal = data.usable_stretches(data.clean_minutes(split="TRAIN"), minutes)
    before_pump = np.zeros(len(i), bool)
    before_pump[data.small_coin_minutes()] = True

    event = i.event_id.notna().to_numpy()
    label = np.where(event, 1, np.where(i["tail"].to_numpy(bool) | (small & ~before_pump), -1, 0))
    size = i.event_id.map(i.event_id.value_counts()).to_numpy(float)
    weight = np.where(event, 1 / np.sqrt(np.where(event, size, 1)), 1.0)

    use = version & (i.split == "TRAIN").to_numpy()
    if left_out != "F1_pump_dump":
        use |= small & ~before_pump                                      # the day of the pump
    ends = data.usable_stretches(np.flatnonzero(use), minutes)
    rows = data.rows_of(ends, minutes)
    keep = event[rows].any(axis=1)
    if left_out:
        family = (data.family == left_out).to_numpy()
        last = pd.Series(np.where(event, i.event_id, None)).groupby(data._block_start).ffill()                    # a tail belongs to the event before it
        gone = family | (i["tail"].to_numpy(bool) & last.map(dict(zip(i.event_id[event], family[event]))).eq(True).to_numpy())
        keep &= ~gone[rows].any(axis=1)
    pools = {"normal": normal, "events": rows[keep], "small_coins": np.empty(0, int)}
    if left_out != "F1_pump_dump":
        pools["small_coins"] = data.usable_stretches(np.flatnonzero(before_pump), minutes)
    return pools, label, weight


def fit_xgboost(data, normal, seed):
    """One disturbed minute per stretch, seen through the window of M1; as many normal windows, with the weights of M1."""
    cfg, W = config.load("unseen"), config.load("models")["window_candidates"][0]
    n, length = cfg["xgboost_stretches"], cfg["sequence_transformer"]["minutes"]
    rng, gen = np.random.default_rng([seed, 21]), torch.Generator().manual_seed(seed)
    draw = lambda k: rng.choice(normal, k)[:, None] + np.arange(1 - length, 1)
    parts = []
    for _ in range(0, n, 10_000):
        a, b = (torch.from_numpy(data.x[draw(10_000)]) for _ in range(2))
        x, label = disturb(a, b[torch.randperm(len(b), generator=gen)], gen, cfg["sequence_transformer"]["disturb"])
        at = (torch.rand(label.shape, generator=gen) * (label == 1)).argmax(dim=1).numpy()
        parts.append(x.numpy()[np.arange(len(x))[:, None], at[:, None] + np.arange(1 - W, 1)])
    x = np.concatenate([*parts, data.x[draw(2 * n)[:, -W:]]])
    y = np.r_[np.ones(sum(map(len, parts))), np.zeros(len(x) - sum(map(len, parts)))].astype(np.float32)
    share = config.load("models")["data"]["positive_share"]
    w = np.where(y == 1, share / y.sum(), (1 - share) / (1 - y).sum()) * len(y)
    val = rng.random(len(y)) < 1 / 6
    return DisturbedXGBoost().fit(x[~val], y[~val], w[~val].astype(np.float32), x[val], y[val], w[val].astype(np.float32), seed)


def train_all(data):
    """Train what is missing; finished models are kept. One extra transformer per family that is left out."""
    seeds = config.load("unseen")["seeds"]
    families = sorted(data.family.dropna().unique())
    jobs = [("sequence_transformer", s, None) for s in seeds] + [("sequence_transformer", seeds[0], f) for f in families] + [("xgboost_disturbed", s, None) for s in seeds]
    x, ready = np.nan_to_num(data.x), {}                                  # the pools hold only stretches without gaps
    for name, seed, left_out in jobs:
        f = folder(name, seed, left_out)
        if (f / "manifest.json").exists():
            if read_json(f, "manifest.json")["settings"] == settings():
                continue
            shutil.rmtree(f)
        t0 = time.time()
        if left_out not in ready:
            ready = {left_out: stretches(data, left_out)}
        pools, label, weight = ready[left_out]
        if name == "sequence_transformer":
            m = SequenceTransformer().fit_sequences(x, pools, label, weight, seed)
        else:
            m = fit_xgboost(data, pools["normal"], seed)
        m.save(f)
        write_json(f, "manifest.json", {"detector": name, "seed": seed, "left_out": left_out, "settings": settings(), "stretches": {n: len(p) for n, p in pools.items()},
                                        "seconds": round(time.time() - t0, 1)})
        log.info("trained %s on %s in %.0f s, stretches %s", f.relative_to(f.parents[1]), torch_tools.device(), time.time() - t0, {n: len(p) for n, p in pools.items()})

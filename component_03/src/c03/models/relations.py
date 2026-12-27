"""Training of protocol M3: do the features still relate to each other as usual?

  comovement              correlations between the features and a PCA learned on normal minutes
  feature_graph           temporal graph network with the features as nodes
  feature_graph_no_edges  the same network without its edges (ablation)
No manipulation family is shown to any of them, so the same models serve every left-out family.
"""
import logging
import shutil
import time

import numpy as np

from c03.common import config, paths
from c03.common.hashing import sha256_config
from c03.models import torch_tools, train
from c03.models.base import read_json, write_json
from c03.models.comovement import Comovement
from c03.models.graph import FeatureGraph, FeatureGraphNoEdges

log = logging.getLogger("c03.models")
CLASSES = {c.name: c for c in (Comovement, FeatureGraph, FeatureGraphNoEdges)}


def seeds(name):
    return [0] if name == "comovement" else config.load("relations")["feature_graph"]["seeds"]


def folder(name, seed):
    return paths.models_dir() / "m3" / f"{name}_s{seed}"


def settings():
    return sha256_config({"m1": train.settings(), "disturb": config.load("unseen")["sequence_transformer"]["disturb"], "relations": config.load("relations")})


def load(name, seed):
    f = folder(name, seed)
    if not (f / "manifest.json").exists() or read_json(f, "manifest.json")["settings"] != settings():
        raise ValueError(f"{f} is missing or was trained with other settings: run `models relations`")
    return CLASSES[name].load(f)


def normal_rows(data, minutes, n=None, seed=0):
    """[n, minutes] rows of normal TRAIN stretches."""
    ends = data.usable_stretches(data.clean_minutes(split="TRAIN"), minutes)
    if n and n < len(ends):
        ends = np.sort(np.random.default_rng([seed, 31]).choice(ends, n, replace=False))
    return data.rows_of(ends, minutes)


def train_all(data):
    """Train what is missing; finished models are kept."""
    x, cfg = np.nan_to_num(data.x), config.load("relations")
    for name, cls in CLASSES.items():
        for seed in seeds(name):
            f = folder(name, seed)
            if (f / "manifest.json").exists():
                if read_json(f, "manifest.json")["settings"] == settings():
                    continue
                shutil.rmtree(f)
            t0, m = time.time(), cls()
            if name == "comovement":
                rows = normal_rows(data, m.minutes, cfg["comovement"]["windows"], seed)
                m.fit(x[rows])
            else:
                rows = normal_rows(data, m.minutes, 1_000_000, seed)          # enough for all steps, a third of the memory
                m.fit_sequences(x, rows, seed)
            m.save(f)
            write_json(f, "manifest.json", {"detector": name, "seed": seed, "settings": settings(), "normal": len(rows), "seconds": round(time.time() - t0, 1)})
            log.info("trained %s on %s in %.0f s", f.name, torch_tools.device(), time.time() - t0)

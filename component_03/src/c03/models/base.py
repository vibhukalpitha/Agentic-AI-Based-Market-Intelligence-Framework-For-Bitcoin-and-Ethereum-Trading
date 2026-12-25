"""One interface for every detector, so scoring, explanations and the live service never care which model it is.

fit(x, y, w, x_val, y_val, w_val, seed) - x is [windows, minutes, features]; y and w are None for models of normal data
score(x)                                - higher = more unusual, one number per window, runs on a CPU
save(folder) / load(folder)
"""
import json
from pathlib import Path

import numpy as np


class Detector:
    name = ""
    supervised = True

    def fit(self, x, y, w, x_val, y_val, w_val, seed):
        raise NotImplementedError

    def score(self, x):
        raise NotImplementedError

    def save(self, folder):
        raise NotImplementedError

    @classmethod
    def load(cls, folder):
        raise NotImplementedError


def squash(x):
    """Heavy-tailed z-values to a range neural networks can learn from: sign(z) * log(1 + |z|)."""
    return np.sign(x) * np.log1p(np.abs(x))


def write_json(folder, name, content):
    Path(folder).mkdir(parents=True, exist_ok=True)
    (Path(folder) / name).write_text(json.dumps(content, indent=2), encoding="utf-8")


def read_json(folder, name):
    return json.loads((Path(folder) / name).read_text(encoding="utf-8"))

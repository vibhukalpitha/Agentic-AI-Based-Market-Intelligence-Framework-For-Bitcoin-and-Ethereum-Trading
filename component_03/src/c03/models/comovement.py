"""Do the features still move together as usual? (protocol M3, idea: MSCRED, Zhang et al. 2019)

The correlations between all pairs of features over the last 5, 15 and 30 minutes are compared with normal minutes: score = what a PCA
learned on normal minutes cannot explain. No labels and no disturbances are used.
"""
from pathlib import Path

import numpy as np

from c03.common import config
from c03.models.base import Detector, squash


class Comovement(Detector):
    name = "comovement"
    supervised = False

    def __init__(self):
        cfg = config.load("relations")["comovement"]
        self.spans, self.noise, self.kept = cfg["minutes"], cfg["noise"], cfg["kept_variance"]
        self.minutes = max(self.spans)

    def correlations(self, x):
        """[n, minutes, features] -> [n, spans * pairs]."""
        x, parts = squash(x).astype(np.float32), []
        a, b = np.triu_indices(x.shape[2], 1)
        for k in self.spans:
            d = x[:, -k:] - x[:, -k:].mean(axis=1, keepdims=True)
            c = d.transpose(0, 2, 1) @ d / k
            s = np.sqrt(np.einsum("nii->ni", c) + self.noise)
            parts.append(c[:, a, b] / (s[:, a] * s[:, b]))
        return np.concatenate(parts, axis=1)

    def fit(self, x, y=None, w=None, x_val=None, y_val=None, w_val=None, seed=0):
        c = np.concatenate([self.correlations(x[k:k + 10_000]) for k in range(0, len(x), 10_000)])
        self.mean, self.std = c.mean(axis=0), c.std(axis=0) + 1e-6
        value, vector = np.linalg.eigh(np.cov(self._scaled(c).T))
        value, vector = value[::-1], vector[:, ::-1]
        n = int(np.searchsorted(np.cumsum(value) / value.sum(), self.kept)) + 1
        self.usual = vector[:, :n].astype(np.float32)
        return self

    def _scaled(self, c):
        return np.clip((c - self.mean) / self.std, -10, 10)

    def score(self, x):
        out = [np.empty(0)]
        for k in range(0, len(x), 10_000):
            c = self._scaled(self.correlations(x[k:k + 10_000]))
            out.append(((c - c @ self.usual @ self.usual.T) ** 2).mean(axis=1))
        return np.concatenate(out).astype(np.float64)

    def save(self, folder):
        Path(folder).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(folder) / "normal.npz", mean=self.mean, std=self.std, usual=self.usual)

    @classmethod
    def load(cls, folder):
        m = cls()
        with np.load(Path(folder) / "normal.npz") as f:
            m.mean, m.std, m.usual = f["mean"], f["std"], f["usual"]
        return m

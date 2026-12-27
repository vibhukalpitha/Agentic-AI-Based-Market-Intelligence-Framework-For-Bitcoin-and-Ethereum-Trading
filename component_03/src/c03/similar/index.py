"""Similar moments of the past: nearest neighbours among earlier stretches only (protocol E1, part C)."""
import numpy as np

from c03.common import config
from c03.models.base import squash


def plain_vector(x):
    """Comparison without learning: mean and spread of every feature over the last half hour."""
    s = squash(x[:, -config.load("evidence")["similar"]["plain_minutes"]:].astype(np.float32))
    return np.concatenate([s.mean(axis=1), s.std(axis=1)], axis=1)


def vector(scorer, x):
    """The learned vector if this model version has a sequence transformer."""
    return learned_vector(scorer, x) if "sequence_transformer" in scorer.detectors else plain_vector(x)


def learned_vector(scorer, x, part=8192):
    """Inner state of the sequence transformer; the states of the seeds stand side by side, because they have no common axes."""
    m = scorer.detectors["sequence_transformer"]
    w = x[:, -scorer.look_back["sequence_transformer"]:]
    return np.concatenate([np.concatenate([k.state(w[i:i + part]) for i in range(0, len(w), part)]) for k in m], axis=1).astype(np.float32)


class Index:
    """Vectors of past stretches with their last minute (as integer minutes since 1970) and coin."""

    def __init__(self, vectors, minute, group):
        self.mean, self.std = vectors.mean(axis=0), vectors.std(axis=0) + 1e-6
        self.v, self.minute, self.group = self._scaled(vectors), np.asarray(minute), np.asarray(group)

    def _scaled(self, v):
        v = (np.asarray(v, np.float32) - self.mean) / self.std
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)

    def nearest(self, vector, minute, group, k, window):
        """Positions and closeness (1 = the same) of the k closest stretches that ended before the asked one began, at least a day away from each other."""
        c = config.load("evidence")["similar"]
        near = self.v @ self._scaled(np.asarray(vector)[None])[0]
        allowed = (self.group == group) & (self.minute <= minute - window - c["gap_minutes"])
        near = np.where(allowed, near, -np.inf)
        out, taken = [], []
        for i in np.argsort(-near)[: 200 * k]:
            if not np.isfinite(near[i]) or len(out) == k:
                break
            if all(abs(self.minute[i] - t) >= c["apart_minutes"] for t in taken):
                out.append(i)
                taken.append(self.minute[i])
        return np.array(out, int), near[out] if out else np.empty(0)

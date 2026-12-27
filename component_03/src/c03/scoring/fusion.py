"""From detector scores to one fused score: ranks among normal minutes, then one or two channels (protocols S4 and M2)."""
import numpy as np
import pandas as pd

LONG = {"sequence_known": "known", "sequence_unknown": "unknown"}      # the two outputs of the sequence transformer (protocol M2)


def detectors_of(channels):
    """Names of the saved detectors behind the inputs of a fusion."""
    return sorted({"sequence_transformer" if n in LONG else n for c in channels for n in c})


class TailRank:
    """r = -log10(share of normal minutes with a score at least as high), after Kriegel et al. 2011.

    Stored as at most 400 points and read by interpolation. Above the largest normal score r keeps rising, by at most 1.
    """

    def __init__(self, x, r):
        self.x, self.r = np.asarray(x, float), np.asarray(r, float)

    @classmethod
    def fit(cls, normal_scores):
        s = np.sort(np.asarray(normal_scores, float))[::-1]
        k = np.unique(np.geomspace(1, len(s), 400).astype(int))
        table = pd.DataFrame({"x": s[k - 1], "r": -np.log10(k / len(s))}).groupby("x").r.min()       # ties share the larger group
        return cls(table.index.to_numpy(), table.to_numpy())

    def __call__(self, scores):
        s = np.asarray(scores, float)
        out = np.interp(s, self.x, self.r)
        low = np.interp(self.r[-1] - 1, self.r, self.x)                        # score that is 10 times as common as the largest
        step = max(self.x[-1] - low, 1e-9)
        out = np.where(s > self.x[-1], self.r[-1] + np.minimum((s - self.x[-1]) / step, 1.0), out)
        return np.where(np.isnan(s), np.nan, out)

    def to_dict(self):
        return {"x": self.x.tolist(), "r": self.r.tolist()}


class Fusion:
    """Channels of detectors. A channel is the mean of its ranks; with several channels each is ranked again and the largest counts.

    So one channel can raise an alert alone, and all channels together still share one budget of false alerts.
    """

    def __init__(self, channels, again=None):
        self.channels, self.again = channels, again
        self.inputs = [n for c in channels for n in c]

    @classmethod
    def fit(cls, channels, normal_ranks):
        f = cls(channels)
        if len(channels) > 1:
            f.again = [TailRank.fit(x) for x in f.parts(normal_ranks)]
        return f

    def parts(self, ranks):
        x = [sum(ranks[n] for n in c) / len(c) for c in self.channels]
        return [r(v) for r, v in zip(self.again, x)] if self.again else x

    def __call__(self, ranks):
        x = self.parts(ranks)
        return x[0] if len(x) == 1 else np.max(x, axis=0)

    def to_dict(self):
        return {"channels": self.channels, "again": [r.to_dict() for r in self.again] if self.again else None}

    @classmethod
    def from_dict(cls, d):
        return cls(d["channels"], [TailRank(**r) for r in d["again"]] if d["again"] else None)

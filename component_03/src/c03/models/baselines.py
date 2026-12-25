"""Simple rules every model has to beat. They only look at the newest minute of the window."""
import pickle
from pathlib import Path

import numpy as np

from c03.common import config
from c03.features.trade_features import feature_names
from c03.models.base import Detector


class _Rule(Detector):
    supervised = False

    def fit(self, *_):
        return self

    def save(self, folder):
        Path(folder).mkdir(parents=True, exist_ok=True)

    @classmethod
    def load(cls, folder):
        return cls()


class MaxZ(_Rule):
    """Largest absolute z of all features. z is clipped, so the mean absolute z breaks ties."""
    name = "max_z"

    def score(self, x):
        a = np.abs(x[:, -1].astype(np.float64))
        return a.max(axis=1) + 0.01 * a.mean(axis=1)


class OneLiner(_Rule):
    """z of log volume, nothing else."""
    name = "one_liner"

    def score(self, x):
        return x[:, -1, feature_names().index("log_volume")].astype(np.float64)


class IsolationForest(Detector):
    """Liu, Ting and Zhou 2008."""
    name = "isolation_forest"
    supervised = False

    def __init__(self):
        self.model = None

    def fit(self, x, y, w, x_val, y_val, w_val, seed):
        from sklearn.ensemble import IsolationForest as Forest
        cfg = config.load("models")["isolation_forest"]
        self.model = Forest(n_estimators=cfg["trees"], random_state=seed, n_jobs=-1).fit(x[: cfg["windows"], -1])
        return self

    def score(self, x):
        return -self.model.score_samples(x[:, -1])

    def save(self, folder):
        Path(folder).mkdir(parents=True, exist_ok=True)
        (Path(folder) / "model.pkl").write_bytes(pickle.dumps(self.model))

    @classmethod
    def load(cls, folder):
        m = cls()
        m.model = pickle.loads((Path(folder) / "model.pkl").read_bytes())      # only ever our own files
        return m

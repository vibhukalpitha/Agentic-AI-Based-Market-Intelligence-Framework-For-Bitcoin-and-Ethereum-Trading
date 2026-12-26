"""Gradient-boosted trees on the flattened window (Chen and Guestrin 2016). Score = log-odds of an event."""
from pathlib import Path

import numpy as np
import xgboost

from c03.common import config
from c03.models.base import Detector


def _device():
    return "cuda" if xgboost.build_info().get("USE_CUDA") and _has_gpu() else "cpu"


def _has_gpu():
    import torch
    return torch.cuda.is_available()


class XGBoost(Detector):
    name = "xgboost"

    def __init__(self):
        self.booster = None

    def fit(self, x, y, w, x_val, y_val, w_val, seed):
        cfg = config.load("models")["xgboost"]
        params = {k: cfg[k] for k in ("max_depth", "learning_rate", "subsample", "colsample_bytree", "min_child_weight")}
        params |= {"objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist", "device": _device(), "seed": seed}
        train = xgboost.QuantileDMatrix(x.reshape(len(x), -1), y, weight=w)
        val = xgboost.QuantileDMatrix(x_val.reshape(len(x_val), -1), y_val, weight=w_val, ref=train)
        b = xgboost.train(params, train, cfg["n_estimators"], evals=[(val, "val")], early_stopping_rounds=cfg["patience"], verbose_eval=False)
        self.booster = b[: b.best_iteration + 1]
        self.booster.set_param({"device": "cpu"})
        return self

    def score(self, x):
        self.booster.set_param({"device": _device()})
        parts = [self.booster.predict(xgboost.DMatrix(x[i:i + 100_000].reshape(len(x[i:i + 100_000]), -1)), output_margin=True) for i in range(0, len(x), 100_000)]
        self.booster.set_param({"device": "cpu"})
        return np.concatenate(parts).astype(np.float64) if parts else np.empty(0)

    def save(self, folder):
        Path(folder).mkdir(parents=True, exist_ok=True)
        self.booster.save_model(Path(folder) / "model.json")

    @classmethod
    def load(cls, folder):
        m = cls()
        m.booster = xgboost.Booster()
        m.booster.load_model(Path(folder) / "model.json")
        m.booster.set_param({"device": "cpu"})
        return m

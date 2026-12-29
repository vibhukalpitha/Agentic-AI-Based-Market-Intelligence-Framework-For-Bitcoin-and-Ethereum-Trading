"""Scores minutes with one released model version. Used by the explanations, the live service and the release checks."""
import numpy as np
import pandas as pd

from c03.common import config
from c03.engine import bundle
from c03.features import build as features
from c03.models.base import read_json
from c03.scoring.fusion import Fusion, TailRank
from c03.scoring.saved import fingerprint


def load_detector(name, folder):
    from c03.models import refresh, scan
    return scan.Scan.load(folder) if name == "scan" else refresh.load_class(name, folder)


class Scorer:
    def __init__(self, folder):
        self.folder, self.about = folder, read_json(folder, "manifest.json")
        if self.about["features"] != features.settings_hash():
            raise ValueError(f"model version {self.about['version']} belongs to other feature settings")
        self.detectors = {}
        for name, seeds in self.about["detectors"].items():
            for s in seeds:
                if fingerprint(folder / "detectors" / s["folder"]) != s["fingerprint"]:
                    raise ValueError(f"{folder / 'detectors' / s['folder']} was changed after the release")
            self.detectors[name] = [load_detector(name, folder / "detectors" / s["folder"]) for s in seeds]
        self.prepare()

    def prepare(self):
        self.rank = {n: TailRank(**r) for n, r in self.about["rank"].items()}
        self.fusion, self.levels = Fusion.from_dict(self.about["fusion"]), self.about["levels"]
        look_back = {n: getattr(m[0], "minutes", None) or self.about["window_minutes"] for n, m in self.detectors.items()}
        self.look_back, self.minutes = look_back, max(look_back.values())

    @property
    def background(self):
        with np.load(self.folder / "background.npz") as f:
            return f["x"][:, -self.minutes:]

    def ranks(self, x):
        """{input of the fusion: rank} for windows [n, minutes, features] without gaps."""
        out = {}
        for name, seeds in self.detectors.items():
            w = x[:, -self.look_back[name]:]
            if name == "sequence_transformer":
                both = np.mean([m.both(w) for m in seeds], axis=0)
                out |= {n: self.rank[n](both[:, k]) for k, n in enumerate(bundle.LONG) if n in self.rank}
            else:
                out[name] = self.rank[name](np.mean([m.score(w) for m in seeds], axis=0))
        return out

    def fused(self, x, part=4096):
        return np.concatenate([self.fusion(self.ranks(x[k:k + part])) for k in range(0, len(x), part)]) if len(x) else np.empty(0)

    def table(self, z, first=0, part=4096):
        """{input or "fused": one number per row of z from row `first` on}. NaN where the stretch before a row has a gap."""
        bad = np.r_[0, np.cumsum(np.isnan(z).any(axis=1))]
        ends = np.arange(max(first, self.minutes - 1), len(z))
        ends = ends[bad[ends + 1] == bad[ends - self.minutes + 1]]
        out = {n: np.full(len(z) - first, np.nan) for n in (*self.fusion.inputs, "fused")}
        for k in range(0, len(ends), part):
            e = ends[k:k + part]
            r = self.ranks(z[e[:, None] + np.arange(1 - self.minutes, 1)])
            for n in self.fusion.inputs:
                out[n][e - first] = r[n]
            out["fused"][e - first] = self.fusion(r)
        return out


class MonthScorer(Scorer):
    """The score as it was in one month of the monthly refresh. Nobody released it as a version; its ranks and fusion were stored when TEST was opened.

    Without stored ranks (the months of DEV) only the detectors themselves can be used.
    """

    def __init__(self, month):
        from c03.models import refresh, scan
        from c03.scoring import integrity
        from c03.scoring.fusion import detectors_of
        score, self.month = integrity.active(), month
        stored = read_json(integrity.folder(), "month_ranks.json").get(month) if (integrity.folder() / "month_ranks.json").exists() else None
        channels = score["candidates"][score["chosen"]]["channels"]
        self.detectors = {n: [scan.load(month)] if n == "scan" else [refresh.load(month, n, k) for k in refresh.seeds(n)] for n in detectors_of(channels)}
        self.about = {"version": f"month {month}", "features": features.settings_hash(), "levels": score["levels"], "window_minutes": read_json(refresh.train.round_folder(), "result_M1.json")["window_minutes"],
                      **(stored or {"rank": {}, "fusion": Fusion(channels).to_dict()})}
        self.prepare()
        self._background = None

    @property
    def background(self):
        """Normal stretches of the days before the month."""
        if self._background is None:
            until = f"{pd.Timestamp(self.month) - pd.Timedelta(days=1):%Y-%m-%d}"
            self._background = bundle.draw_background(until, config.load("unseen")["sequence_transformer"]["minutes"], config.load("evidence")["explain"]["background"] * 2)[:, -self.minutes:]
        return self._background

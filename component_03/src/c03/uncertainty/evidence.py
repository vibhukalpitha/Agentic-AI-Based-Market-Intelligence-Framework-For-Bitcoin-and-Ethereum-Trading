"""How sure can we be of an alert? Four checks, an evidence level and a decision (protocol E1, part B)."""
import numpy as np
import pandas as pd

from c03.common import config

CHECKS = ("rare", "lasting", "models_agree", "data_clean")
LEVELS = ("LIMITED", "MODERATE", "STRONG")


def checks(p, state, ranks, clean):
    """One row per minute (consecutive minutes). ranks: {detector: rank}; clean: False where the minute has a data problem."""
    c = config.load("evidence")["checks"]
    unusual = pd.Series(np.isin(state, ("WATCH", "ALERT")).astype(float))
    votes = sum((np.nan_to_num(r, nan=-1) >= -np.log10(c["agree_share"])).astype(int) for r in ranks.values())
    ok = pd.Series(np.asarray(clean, float)).rolling(c["clean_minutes"], min_periods=1).min()
    return pd.DataFrame({"rare": np.nan_to_num(p, nan=1.0) <= c["rare_p"], "lasting": (unusual.rolling(c["lasting"]["of"], min_periods=1).sum() >= c["lasting"]["minutes"]).to_numpy(),
                         "models_agree": votes >= c["agree_detectors"], "data_clean": (ok == 1).to_numpy()})


def level(table):
    """All four checks: STRONG; three: MODERATE; fewer: LIMITED."""
    return np.array(LEVELS, object)[np.clip(table[list(CHECKS)].sum(axis=1).to_numpy() - 2, 0, 2)]


def decision(state):
    """Between the two levels the honest answer is that we cannot tell."""
    return pd.Series(state).map({"NORMAL": "normal", "WATCH": "cannot_tell", "ALERT": "abnormal"}).to_numpy(object)


def highest(levels):
    """Level of an episode: the best its minutes reached."""
    return LEVELS[max(LEVELS.index(x) for x in levels)]

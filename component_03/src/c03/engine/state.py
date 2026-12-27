"""From fused score and ranks to the stored minutes and episodes. The history and the live service use the same functions."""
import numpy as np
import pandas as pd

from c03.common import config
from c03.scoring import integrity
from c03.uncertainty import evidence


def alert_id(symbol, minute):
    return f"{symbol}-{pd.Timestamp(int(minute) * 60, unit='s'):%Y%m%dT%H%M}"


def minute_rows(symbol, minute, p, level, levels, ranks, clean, version):
    """One dictionary per minute. level: the ALERT level of each minute."""
    level = np.asarray(level, float)
    watch = level * levels["watch"] / levels["alert"]
    state = integrity.states(p, level, watch)
    checks = evidence.checks(p, state, ranks, clean)
    score = integrity.display_score(p, levels["alert"], levels["watch"])
    # the adaptive level moves; the bands of the shown score follow the state, so colour and state never disagree
    bands = config.load("scoring")["display_score"]["colour_bands"]
    score = np.where(state == "ALERT", np.minimum(score, bands["alert_below"] - 0.1), np.where(state == "WATCH", np.clip(score, bands["alert_below"], bands["watch_below"] - 0.1), np.where(state == "NORMAL", np.maximum(score, bands["watch_below"]), np.nan)))
    evidence_level = np.where(state == "NO_DATA", None, evidence.level(checks))
    bits = checks[list(evidence.CHECKS)].to_numpy(int) @ (1 << np.arange(4))
    return [{"symbol": symbol, "ts": int(m), "state": s, "integrity_score": None if v != v else round(float(v), 1), "p_value": None if q != q else float(q), "evidence_level": e, "checks": int(b), "source": "trades", "model_version": version}
            for m, s, v, q, e, b in zip(minute, state, score, p, evidence_level, bits)]


def named_checks(bits):
    return {n: bool(int(bits or 0) >> k & 1) for k, n in enumerate(evidence.CHECKS)}


def episode_row(symbol, rows, closed, version):
    """rows: the minutes from the first to the last ALERT minute."""
    alerts = [r for r in rows if r["state"] == "ALERT"]
    return {"alert_id": alert_id(symbol, rows[0]["ts"]), "symbol": symbol, "start_ts": rows[0]["ts"], "end_ts": rows[-1]["ts"] if closed else None, "state": "ALERT", "lowest_score": min(r["integrity_score"] for r in alerts),
            "evidence_level": evidence.highest([r["evidence_level"] for r in alerts]), "recovered": None, "recovery_minutes": None, "impact_level": None, "model_version": version}


def episode_rows(symbol, rows, version):
    hit = np.array([r["state"] == "ALERT" for r in rows])
    return [episode_row(symbol, rows[a:b + 1], True, version) for a, b in integrity.episodes(hit, config.load("scoring")["episode_gap_minutes"])]

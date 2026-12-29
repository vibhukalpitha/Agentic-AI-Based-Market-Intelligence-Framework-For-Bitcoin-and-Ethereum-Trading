"""Answers of the API as plain dictionaries (docs/API_CONTRACT.md). Knows the database, the live models and the files; knows nothing about HTTP."""
import datetime as dt

import numpy as np
import pandas as pd

from c03 import __version__
from c03.common import config, paths
from c03.engine import registry, state
from c03.engine.publish import STRETCH, baseline_minutes, library_file
from c03.explain import shapley
from c03.features.trade_features import feature_names
from c03.impact import measure, survival
from c03.impact import run as impact
from c03.similar import index as similar
from c03.store.repository import minute_number, text
from c03.uncertainty import evidence

LIMITATIONS = ["The score is a statistical flag. It does not prove manipulation.", "It says how unusual a minute is, not where the price goes.", "Only trades of Binance spot are seen, no other exchange."]


class NotFound(Exception):
    pass


class NotReady(Exception):
    pass


def minute_object(r):
    return {"symbol": r["symbol"], "ts": text(r["ts"]), "state": r["state"], "integrity_score": r["integrity_score"], "p_value": r["p_value"], "source": r["source"]}


def episode_object(r):
    return {"alert_id": r["alert_id"], "symbol": r["symbol"], "start": text(r["start_ts"]), "end": text(r["end_ts"]), "state": r["state"], "lowest_score": r["lowest_score"], "evidence_level": r["evidence_level"],
            "recovered": None if r["recovered"] is None else bool(r["recovered"]), "recovery_minutes": r["recovery_minutes"], "impact_level": r["impact_level"]}


class Service:
    def __init__(self, repo, scorer=None):
        self.repo, self._scorer, self.live, self._libraries, self._namer = repo, scorer, None, {}, None

    @property
    def scorer(self):
        if self._scorer is None:
            self._scorer = registry.current()
        return self._scorer

    def health(self):
        return {"status": "ok", "version": __version__, "contract_version": config.load("api")["contract_version"], "live": bool(self.live and self.live.connected)}

    def _minute(self, symbol, at=None):
        r = self.repo.minute(symbol, None if at is None else minute_number(at))
        if r is None:
            raise NotFound(f"no scored minute of {symbol}" + (f" at {at}" if at else ""))
        return r

    def status(self, symbol, at=None):
        return minute_object(self._minute(symbol, at))

    def windows(self, symbol, start, end):
        return {"symbol": symbol, "items": [minute_object(r) for r in self.repo.minutes(symbol, minute_number(start), minute_number(end))]}

    def alerts(self, symbol, start, end):
        return {"items": [episode_object(r) for r in self.repo.episodes(symbol, minute_number(start), minute_number(end))]}

    def day(self, symbol, date):
        a = pd.Timestamp(date)
        b = a + pd.Timedelta(days=1)
        return {"symbol": symbol, "date": f"{a:%Y-%m-%d}", "minutes": self.windows(symbol, a, b)["items"], "episodes": self.alerts(symbol, a, b)["items"]}

    def bars(self, symbol, start, end):
        a, b = minute_number(start), minute_number(end)
        rows = {r["ts"]: r for r in self._stored_bars(symbol, a, b)} | {r["ts"]: r for r in self.repo.bars(symbol, a, b)}
        return {"symbol": symbol, "items": [{"ts": text(m), **{c: r[c] for c in ("open", "high", "low", "close", "volume", "n_trades")}} for m, r in sorted(rows.items())]}

    @staticmethod
    def _stored_bars(symbol, a, b):
        root, out = paths.data_dir() / "barstore_v2" / "bars_1m" / symbol, []
        for d in range(a // 1440, (b - 1) // 1440 + 1):
            date = str(np.datetime64(d, "D"))
            f = root / date[:4] / f"{symbol}_{date}.parquet"
            if f.exists():
                t = pd.read_parquet(f, columns=["open", "high", "low", "close", "volume", "n_trades"])
                for m in range(max(a, d * 1440), min(b, (d + 1) * 1440)):
                    r = t.iloc[m - d * 1440]
                    out.append({"ts": m, "n_trades": int(r["n_trades"]), **{c: (None if r[c] != r[c] else float(r[c])) for c in ("open", "high", "low", "close", "volume")}})
        return out

    def reliability(self, symbol, at):
        r = self._minute(symbol, at)
        return {"evidence_level": r["evidence_level"], "checks": state.named_checks(r["checks"]), "decision": None if r["state"] == "NO_DATA" else str(evidence.decision([r["state"]])[0]), "p_value": r["p_value"]}

    def _window(self, symbol, minute, minutes=STRETCH):
        """The normalised stretch before a minute: from the live memory, otherwise from the feature history."""
        coin = self.live.coins.get(symbol) if self.live else None
        if coin and 0 <= coin.minute - minute < len(coin.z) - minutes:
            end = len(coin.z) - (coin.minute - minute)
            z = coin.z[end - minutes:end]
        else:
            t = pd.Timestamp(minute * 60, unit="s", tz="UTC")
            f = paths.data_dir() / "features" / f"{symbol}.parquet"
            if not f.exists():
                raise NotReady("the feature history is missing")
            z = pd.read_parquet(f, columns=["ts_utc", *feature_names()], filters=[("ts_utc", ">", t - pd.Timedelta(minutes=minutes)), ("ts_utc", "<=", t)])[feature_names()].to_numpy(np.float32)
        if len(z) < minutes or not np.isfinite(z).all():
            raise NotFound(f"no complete data for the {minutes} minutes before {text(minute)}")
        return z

    def _kept(self, kind, key, compute):
        version = self.scorer.about["version"]
        found = self.repo.answer(kind, key, version)
        return found if found is not None else self.repo.save_answer(kind, key, version, compute())

    def explain(self, symbol, at):
        m = minute_number(at)
        return self._kept("explain", f"{symbol}-{m}", lambda: {k: v for k, v in shapley.explain(self.scorer, self._window(symbol, m)).items() if k in ("groups", "models")})

    def pattern(self, alert_id):
        """The closest known pattern of an alert. While the alert is open the answer can still change."""
        from c03.pattern import namer, study
        e = self._episode(alert_id)
        if self._namer is None:
            choice = study.frozen()
            if choice is None or choice["alpha"] is None:
                raise NotReady("the names of the patterns are not released yet")
            self._namer = namer.Namer.load(study.folder() / choice["settings"]), choice["alpha"], choice["settings"]
        last = e["end_ts"]
        if last is None:                                                      # still open: up to now, or to the next alert if the service was stopped in between
            last = min([e["start_ts"] + 1440, *(x["start_ts"] - 1 for x in self.repo.episodes(e["symbol"], e["start_ts"], e["start_ts"] + 1440) if x["start_ts"] > e["start_ts"])])
        rows = self.repo.minutes(e["symbol"], e["start_ts"], last + 1)
        m = rows[namer.asked_minute([np.nan if r["p_value"] is None else r["p_value"] for r in rows], [r["state"] == "ALERT" for r in rows])]["ts"]

        def compute():
            x = namer.describe(self._window(e["symbol"], m, namer.look_back())[None], [m])
            name = self._namer[0].name(x, self._namer[1])[0]
            return {"alert_id": alert_id, "pattern": name, "label": namer.label(name), "at": text(m)}
        return self._kept("pattern", f"{alert_id}-{m}-{self._namer[2]}", compute)

    def _library(self, symbol):
        if symbol not in self._libraries:
            f = library_file(symbol)
            if not f.exists():
                raise NotReady("the library of similar moments is not built: run `python -m c03 publish`")
            with np.load(f) as x:
                if str(x["version"]) != self.scorer.about["version"]:
                    raise NotReady("the library of similar moments belongs to another model version: run `python -m c03 publish`")
                self._libraries[symbol] = similar.Index(x["vectors"].astype(np.float32), x["minute"], np.zeros(len(x["minute"]), int))
        return self._libraries[symbol]

    def similar(self, symbol, at, k=5):
        m = minute_number(at)
        return self._kept("similar", f"{symbol}-{m}-{k}", lambda: self._similar(symbol, m, k))

    def _similar(self, symbol, m, k):
        library = self._library(symbol)
        vector = similar.vector(self.scorer, self._window(symbol, m)[None])[0]
        at, close = library.nearest(vector, m, 0, k, STRETCH)
        items, order = [], ("NO_DATA", "NORMAL", "WATCH", "ALERT")
        for i, c in zip(at, close):
            end = int(library.minute[i])
            states = [r["state"] for r in self.repo.minutes(symbol, end - STRETCH + 1, end + 1)]
            items.append({"start": text(end - STRETCH + 1), "end": text(end), "closeness": round(float(c), 3), "highest_state": max(states, key=order.index) if states else "NO_DATA", "followed": self._followed(symbol, end)})
        return {"items": items}

    def _followed(self, symbol, end):
        n = config.load("evidence")["similar"]["followed_minutes"]
        close = np.array([r["close"] for r in self._stored_bars(symbol, end, end + n + 1)], float)
        close = close[np.isfinite(close)]
        r = np.diff(np.log(close)) if len(close) > 1 else np.empty(0)
        episodes = self.repo.episodes(symbol, end - STRETCH + 1, end + 1)
        return {"return": round(float(np.log(close[-1] / close[0])), 6) if len(r) else None, "volatility": round(float(np.sqrt((r ** 2).sum())), 6) if len(r) else None, "recovery_minutes": episodes[-1]["recovery_minutes"] if episodes else None}

    def model_info(self):
        a = self.scorer.about
        return {"model_version": a["version"], "config_hash": a["features"], "trained_until": a["trained_until"], "limitations": LIMITATIONS}

    def _episode(self, alert_id):
        r = self.repo.episode(alert_id)
        if r is None:
            raise NotFound(f"no alert {alert_id}")
        return r

    def impact(self, alert_id):
        e = self._episode(alert_id)
        if e["end_ts"] is None:
            raise NotReady("the alert is still open")
        return self._kept("impact", f"{alert_id}-{e['end_ts']}", lambda: self._impact(e))

    def _impact(self, e):
        """Indicators of one alert against what is usual, from an hour before to the end of the horizon. Later alerts end the curve."""
        c = config.load("impact")
        horizon = c["recovery"]["horizon_minutes"]
        first, last = (pd.Timestamp(m * 60, unit="s") for m in (e["start_ts"], e["end_ts"] + horizon))
        begin = f"{first - pd.Timedelta(days=c['usual']['days']):%Y-%m-%d}"
        bars = impact.read_bars(e["symbol"], begin, f"{last:%Y-%m-%d}")
        zero = minute_number(bars["ts_utc"].iloc[0])
        a, b = e["start_ts"] - zero, e["end_ts"] - zero
        if not bars["has_trades"].iloc[a:b + 1].any():
            raise NotReady("the bars of this day are not in the Bar Store yet")
        alert = np.zeros(len(bars), bool)
        for x in self.repo.episodes(e["symbol"], e["start_ts"], e["end_ts"] + horizon + 1):
            alert[max(x["start_ts"] - zero, 0):(x["end_ts"] or x["start_ts"]) - zero + 1] = True
        s = measure.Series(bars["ts_utc"], measure.indicators(bars), alert, bars["has_trades"])
        length = baseline_minutes()
        r, base = s.event(a, b, length), s.baseline(a, length)
        lo, hi, out = max(a - 60, 0), min(b + horizon, len(bars) - 1), []
        for i, n in enumerate(s.names):
            ratio = s.smooth[lo:hi + 1, i] / base[i]
            out.append({"id": n, "peak_change": None if r[f"peak_{n}"] != r[f"peak_{n}"] else round(float(r[f"peak_{n}"]), 2), "recovered": bool(r[f"recovered_{n}"]), "recovery_minutes": int(r[f"minutes_{n}"]) if r[f"recovered_{n}"] else None,
                        "series": [{"minute": lo + k - a, "value": None if v != v else round(float(v), 3), "usual": 1.0} for k, v in enumerate(ratio)]})
        return {"alert_id": e["alert_id"], "level": e["impact_level"], "recovered": bool(r["recovered"]), "recovery_minutes": int(r["minutes"]) if r["recovered"] else None, "indicators": out}

    def impact_summary(self, symbol):
        horizon = config.load("impact")["recovery"]["horizon_minutes"]
        e = [x for x in self.repo.episodes(symbol) if x["recovered"] is not None]
        starts = np.array([x["start_ts"] for x in e])
        minutes = [x["recovery_minutes"] if x["recovered"] else min(horizon, *(int(s) - x["end_ts"] for s in starts[starts > x["end_ts"]][:1])) if (starts > x["end_ts"]).any() else horizon for x in e]
        recovered = [bool(x["recovered"]) for x in e]
        if not e:
            return {"median_recovery_minutes": None, "share_recovered": {"15": None, "30": None, "60": None}, "share_censored": None, "n_alerts": 0, "curve": []}
        s, curve = survival.summary(minutes, recovered, horizon), survival.curve(minutes, recovered, horizon)
        return {"median_recovery_minutes": s["median_recovery_minutes"], "share_recovered": s["share_recovered"], "share_censored": s["share_censored"], "n_alerts": len(e), "curve": [{"minute": i, "share": round(float(v), 4)} for i, v in enumerate(curve)]}

    def confirm(self, alert_id, answer, note):
        self._episode(alert_id)
        self.repo.confirm(alert_id, answer, note, dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
        return {"alert_id": alert_id, "answer": answer}

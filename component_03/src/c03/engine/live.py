"""Minute by minute on live trades: trades -> bar -> features -> score -> state -> database -> subscribers.

`Coin.step` gives the same numbers as the batch code on the same bars (tests/integration/test_live.py). It is quick enough for one CPU:
the scaling statistics change once an hour, and only the newest stretch is scored.
Trades come from the public Binance stream `<symbol>@trade` (no account, no key). Trades that were lost
with a connection are asked for again by their id; if that fails the minute is NO_DATA. It is never filled with a guess.
"""
import asyncio
import json
import logging
import threading
import time

import numpy as np
import pandas as pd

from c03.common import config, paths
from c03.data import barstore
from c03.engine import state
from c03.features import build as features
from c03.features import normalise, trade_features
from c03.scoring import integrity
from c03.store.repository import BAR

log = logging.getLogger("c03.live")
STREAM = "wss://data-stream.binance.vision/stream?streams={}&timeUnit=MICROSECOND"               # microseconds, like the Bar Store since 2025
REST = "https://data-api.binance.vision/api/v3/historicalTrades"
PAGE = 1000                  # trades per request
CATCH_UP = 120               # minutes that are fetched at the start: the longest stretch a detector looks back over, and a little more
MINUTE_US = 60_000_000
LATE = 2.0                   # seconds a minute stays open for its last trades
DAY = 1440


def empty_bar(minute):
    row = {c: 0.0 for c in trade_features.COLUMNS}
    row |= {c: np.nan for c in ("open", "high", "low", "close", "vwap", "zero_gap_share", "same_qty_share", "top_sec_share")}
    return row | {"ts_utc": pd.Timestamp(int(minute) * 60, unit="s", tz="UTC"), "has_trades": False, "qc_flag": False}


class Coin:
    """Everything one coin needs to remember. Start with bars of at least 15 days."""

    def __init__(self, symbol, scorer, bars):
        self.symbol, self.scorer, self.names = symbol, scorer, trade_features.feature_names()
        self.cfg, self.norm = config.load("scoring"), config.load("features")["normalisation"]
        self.week = self.cfg["reference_days"] * DAY
        bars = bars.reset_index(drop=True)
        keep = self.norm["window_minutes"] + self.week + 2 * DAY
        bars = bars.iloc[-keep:].reset_index(drop=True)
        raw = trade_features.compute(bars)
        z = normalise.normalise(raw)[self.names].to_numpy(np.float32)
        self.minute = int(pd.Timestamp(bars["ts_utc"].iloc[-1]).timestamp() // 60)
        self.raw, self.z, self.bars = raw[self.names].to_numpy(float), z, bars.iloc[-60:]
        first = max(len(z) - self.week - DAY, 0)
        t = scorer.table(z, first=first)
        self.fused, self.ranks = t["fused"], {n: t[n] for n in scorer.fusion.inputs}
        self.clean = (bars["has_trades"].astype(bool) & ~bars.get("qc_flag", pd.Series(False, bars.index)).astype(bool)).to_numpy()[-60:]
        p = integrity.p_values(self.fused)
        self.level, self.recent = scorer.levels["alert"], []
        self.levels = self._levels(p)
        self.episode, self.scale, self.scale_hour = None, None, None

    def _levels(self, p):
        """Adaptive level of every minute; self.level is the one for the next minute."""
        out = np.empty(len(p))
        for i, v in enumerate(p):
            out[i] = self.level
            self._adapt(v)
        return out

    def _adapt(self, p):
        if self.scorer.levels["adaptive"] and p == p:
            base = self.scorer.levels["alert"]
            self.level = min(max(self.level + self.cfg["aci_step"] * base * (base - (p <= self.level)), 0.0), 10 * base)

    def _scaled(self, raw, minute):
        size, step = self.norm["window_minutes"], self.norm["refresh_minutes"]
        if self.scale is None or minute // step != self.scale_hour:
            back = minute % step                                                                  # statistics end strictly before the full hour
            past = self.raw[: len(self.raw) - back][-size:]
            past = past[~np.isnan(past).any(axis=1)]
            self.scale = normalise.past_statistics(past) if len(past) >= self.norm["min_valid_share"] * size else (np.full(len(self.names), np.nan),) * 2
            self.scale_hour = minute // step
        med, scale = self.scale
        if np.isnan(raw).any() or np.isnan(med).any():
            return np.full(len(raw), np.nan, np.float32)
        d = raw - med
        return np.clip(np.divide(d, scale, out=np.zeros_like(d), where=scale > 0), -self.norm["clip"], self.norm["clip"]).astype(np.float32)

    def step(self, bar):
        """One finished minute. Returns (minute row, episode row or None)."""
        minute = int(pd.Timestamp(bar["ts_utc"]).timestamp() // 60)
        if minute <= self.minute:
            raise ValueError(f"{self.symbol}: minute {state.alert_id('', minute)} was already scored")
        while minute > self.minute + 1:                                                            # minutes without any message, e.g. after a restart
            self._push(empty_bar(self.minute + 1))
        return self._push(bar)

    def _push(self, bar):
        minute = self.minute + 1
        self.bars = pd.concat([self.bars, pd.DataFrame([bar])], ignore_index=True).iloc[-60:]
        raw = trade_features.compute(self.bars[trade_features.COLUMNS].reset_index(drop=True))[self.names].to_numpy(float)[-1]
        z = self._scaled(raw, minute)
        self.raw, self.z = np.vstack([self.raw, raw])[-(self.norm["window_minutes"] + 2 * 60):], np.vstack([self.z, z])[-3 * DAY:]
        window, r = self.z[-self.scorer.minutes:], {n: np.nan for n in self.scorer.fusion.inputs}
        fused = np.nan
        if len(window) == self.scorer.minutes and np.isfinite(window).all():
            ranks = self.scorer.ranks(window[None])
            fused, r = float(self.scorer.fusion(ranks)[0]), {n: float(ranks[n][0]) for n in r}
        self.fused = np.r_[self.fused, fused][-(self.week + 1):]
        self.ranks = {n: np.r_[v, r[n]][-60:] for n, v in self.ranks.items()}
        self.clean = np.r_[self.clean, bool(bar["has_trades"]) and not bar.get("qc_flag", False)][-60:]
        p = float("nan")
        past = self.fused[:-1][~np.isnan(self.fused[:-1])]
        if fused == fused and len(past) >= self.cfg["min_reference_share"] * self.week:
            p = float((1 + (past >= fused).sum()) / (1 + len(past)))
        self.recent = [*self.recent, (minute, p, self.level)][-10:]
        self._adapt(p)
        self.minute = minute
        m, q, lv = (np.array(a) for a in zip(*self.recent))
        n = len(m)
        clean = pd.Series(self.clean.astype(float)).rolling(config.load("evidence")["checks"]["clean_minutes"], min_periods=1).min().to_numpy()[-n:] == 1
        row = state.minute_rows(self.symbol, m, q, lv, self.scorer.levels, {k: v[-n:] for k, v in self.ranks.items()}, clean, self.scorer.about["version"])[-1]
        return row, self._episode(row)

    def _episode(self, row):
        """Open, longer or closed. Minutes without data count as quiet."""
        gap = self.cfg["episode_gap_minutes"]
        if self.episode is None:
            if row["state"] != "ALERT":
                return None
            self.episode = [row]
        elif row["state"] == "ALERT":
            self.episode.append(row)
        elif row["ts"] - self.episode[-1]["ts"] < gap:
            return None
        else:
            done, self.episode = self.episode, None
            return state.episode_row(self.symbol, done, True, self.scorer.about["version"])
        return state.episode_row(self.symbol, self.episode, False, self.scorer.about["version"])


class Minutes:
    """Collects the trades of one coin and hands out finished minutes as bars, computed by the Bar Store code itself.

    Trade ids have no holes, so a hole means lost messages. `repair` asks the exchange for exactly these trades. If that fails, the minutes
    they belong to are marked and get no score.
    """

    def __init__(self, symbol, fetch=None):
        self.symbol, self.fetch, self.lock = symbol, fetch or old_trades, threading.Lock()
        self.open, self.last, self.holes, self.broken, self.waiting = {}, None, [], set(), True

    def _keep(self, trade_id, price, qty, time_us, is_buyer_maker):
        self.open.setdefault(time_us // MINUTE_US, []).append((trade_id, price, qty, price * qty, time_us, is_buyer_maker))

    def add(self, trade_id, price, qty, time_us, is_buyer_maker):
        with self.lock:
            minute = time_us // MINUTE_US
            if self.last and trade_id <= self.last[0]:
                return
            if self.last is None:
                self.holes.append((None, trade_id - 1, None, minute))                              # the start: how far back is decided in repair
            elif trade_id > self.last[0] + 1:
                self.holes.append((self.last[0] + 1, trade_id - 1, self.last[1], minute))
            self.last, self.waiting = (trade_id, minute), False
            self._keep(trade_id, price, qty, time_us, is_buyer_maker)

    def repair(self, first_minute):
        """Fetch the trades of all holes; the hole of the start goes back to `first_minute`."""
        with self.lock:
            holes, self.holes = self.holes, []
        for a, b, m, n in holes:
            try:
                found = self._between(a, b) if a is not None else self._back_to(b, first_minute)
                with self.lock:
                    for t in found:
                        self._keep(*t)
                log.info("%s: %d trades fetched again", self.symbol, len(found))
            except (OSError, ValueError, KeyError) as e:
                log.warning("%s: lost trades could not be fetched (%s)", self.symbol, type(e).__name__)
                self.broken |= set(range(first_minute if m is None else m, n + 1))

    def _between(self, a, b):
        out = []
        while a <= b:
            page = [t for t in self.fetch(self.symbol, a) if a <= t[0] <= b]
            if not page or page[0][0] != a:
                raise ValueError("trades are missing at the exchange")
            out += page
            a = page[-1][0] + 1
        return out

    def _back_to(self, b, first_minute):
        out = []
        while b > 0:
            a = max(b - PAGE + 1, 1)
            page = self._between(a, b)
            out = page + out
            if page[0][3] // MINUTE_US < first_minute:
                break
            b = a - 1
        return [t for t in out if t[3] // MINUTE_US >= first_minute]

    def finish(self, minute):
        with self.lock:
            rows, broken = self.open.pop(minute, []), minute in self.broken
            self.broken = {m for m in self.broken if m > minute}
            self.open = {m: r for m, r in self.open.items() if m > minute}
        if not rows or broken:
            return empty_bar(minute) | {"qc_flag": broken}
        t = pd.DataFrame(rows, columns=["id", "price", "qty", "quote_qty", "time", "is_buyer_maker"]).sort_values("id", ignore_index=True)
        date = f"{pd.Timestamp(minute * 60, unit='s'):%Y-%m-%d}"
        return barstore.compute_bars(t, date, self.symbol)[0].iloc[minute % DAY].to_dict()


def old_trades(symbol, from_id):
    """Up to 1000 trades from an id on: [(id, price, qty, time in microseconds, is_buyer_maker)]. Public data, no key."""
    import requests
    r = requests.get(REST, params={"symbol": symbol, "fromId": from_id, "limit": PAGE}, headers={"X-MBX-TIME-UNIT": "MICROSECOND"}, timeout=5)
    r.raise_for_status()                                                                          # requests' errors are OSErrors
    return [(int(t["id"]), float(t["price"]), float(t["qty"]), int(t["time"]), bool(t["isBuyerMaker"])) for t in r.json()]


def last_days(symbol, days=16, until=None):
    """Newest days of the Bar Store, for the start of the live service, with empty minutes up to `until` (a minute number)."""
    files = sorted((paths.data_dir() / "barstore_v2" / "bars_1m" / symbol).rglob("*.parquet"))[-days:]
    if not files:
        raise FileNotFoundError(f"no bars of {symbol} in the Bar Store")
    b = pd.concat([pd.read_parquet(f, columns=[*trade_features.COLUMNS, "qc_flag"]) for f in files]).set_index("ts_utc")
    end = max(b.index[-1], pd.Timestamp(until * 60, unit="s", tz="UTC")) if until else b.index[-1]
    b = b.reindex(pd.date_range(b.index[0], end, freq="min"))
    b["has_trades"], b["qc_flag"] = b["has_trades"].fillna(False).astype(bool), b["qc_flag"].fillna(False).astype(bool)
    return b.rename_axis("ts_utc").reset_index()


class Live:
    """The running service of all coins. publish(message) is called for every finished minute."""

    def __init__(self, scorer, repo, publish=lambda m: None, bars=None, fetch=None):
        self.repo, self.publish, symbols = repo, publish, config.load("data")["symbols"]
        bars = bars or (lambda s: last_days(s, until=int(time.time() // 60) - CATCH_UP))
        self.coins = {s: Coin(s, scorer, bars(s)) for s in symbols}
        self.trades = {s: Minutes(s, fetch) for s in symbols}
        self.connected = False

    def close_minutes(self, symbol, minute):
        """Score everything up to `minute`. While a coin waits for its first trade after a lost connection nothing is scored: the hole is not known yet."""
        coin, trades = self.coins[symbol], self.trades[symbol]
        if trades.waiting:
            return
        first = max(coin.minute + 1, minute - CATCH_UP)
        trades.repair(first)
        for m in range(first, minute + 1):
            self.finish(symbol, m)

    def finish(self, symbol, minute, now=None):
        """Close one minute of one coin. Returns the stored row, or None if it was scored before."""
        coin, bar = self.coins[symbol], self.trades[symbol].finish(minute)
        if minute <= coin.minute:
            return None
        row, episode = coin.step(bar)
        row["delay_ms"] = round(((now or time.time()) - (minute + 1) * 60) * 1000, 1)
        self.repo.save_bars([{**{c: bar[c] for c in BAR if c not in ("symbol", "ts")}, "symbol": symbol, "ts": minute}])
        self.repo.save_minutes([row])
        self.publish({"type": "minute", "row": row})
        if episode:
            self.repo.save_episodes([episode])
            self.publish({"type": "episode", "row": episode})
        return row

    async def clock(self):
        """Every full minute plus LATE seconds: score the minute that ended."""
        while True:
            await asyncio.sleep(60 - (time.time() - LATE) % 60)
            minute = int((time.time() - LATE) // 60) - 1
            for symbol in self.coins:
                try:
                    await asyncio.to_thread(self.close_minutes, symbol, minute)
                except Exception:                                                                 # one bad minute must not stop the service
                    log.exception("%s: minute %s was not scored", symbol, minute)

    async def listen(self):
        import websockets
        url, wait = STREAM.format("/".join(f"{s.lower()}@trade" for s in self.coins)), 1
        while True:
            try:
                async with websockets.connect(url, ping_interval=20) as ws:
                    self.connected, wait = True, 1
                    log.info("connected to the trade stream")
                    async for message in ws:
                        d = json.loads(message)["data"]
                        self.trades[d["s"]].add(int(d["t"]), float(d["p"]), float(d["q"]), int(d["T"]), bool(d["m"]))
            except (OSError, asyncio.TimeoutError, websockets.WebSocketException, ValueError, KeyError) as e:
                log.warning("trade stream lost (%s), again in %d s", type(e).__name__, wait)
            self.connected = False
            for t in self.trades.values():
                t.waiting = True
            await asyncio.sleep(wait)
            wait = min(2 * wait, 60)

    async def run(self):
        await asyncio.gather(self.listen(), self.clock())

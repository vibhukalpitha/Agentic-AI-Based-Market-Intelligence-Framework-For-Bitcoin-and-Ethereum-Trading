"""The only place that talks to a database. C03 owns the tables that start with `c03_`; another database means another connect() and nothing else."""
import json
import sqlite3
import threading
from pathlib import Path

import numpy as np
import pandas as pd

from c03.common import paths

MINUTE = ("symbol", "ts", "state", "integrity_score", "p_value", "evidence_level", "checks", "source", "model_version", "delay_ms")
EPISODE = ("alert_id", "symbol", "start_ts", "end_ts", "state", "lowest_score", "evidence_level", "recovered", "recovery_minutes", "impact_level", "model_version")
BAR = ("symbol", "ts", "open", "high", "low", "close", "volume", "n_trades")
SCHEMA = f"""
CREATE TABLE IF NOT EXISTS c03_minutes (symbol TEXT NOT NULL, ts BIGINT NOT NULL, state TEXT NOT NULL, integrity_score REAL, p_value REAL, evidence_level TEXT, checks INTEGER, source TEXT, model_version TEXT, delay_ms REAL, PRIMARY KEY (symbol, ts));
CREATE TABLE IF NOT EXISTS c03_episodes (alert_id TEXT PRIMARY KEY, symbol TEXT NOT NULL, start_ts BIGINT NOT NULL, end_ts BIGINT, state TEXT, lowest_score REAL, evidence_level TEXT, recovered INTEGER, recovery_minutes INTEGER, impact_level TEXT, model_version TEXT);
CREATE INDEX IF NOT EXISTS c03_episodes_time ON c03_episodes (start_ts);
CREATE TABLE IF NOT EXISTS c03_bars (symbol TEXT NOT NULL, ts BIGINT NOT NULL, open REAL, high REAL, low REAL, close REAL, volume REAL, n_trades INTEGER, PRIMARY KEY (symbol, ts));
CREATE TABLE IF NOT EXISTS c03_answers (kind TEXT NOT NULL, id TEXT NOT NULL, model_version TEXT NOT NULL, body TEXT NOT NULL, PRIMARY KEY (kind, id, model_version));
CREATE TABLE IF NOT EXISTS c03_confirmations (alert_id TEXT PRIMARY KEY, answer TEXT NOT NULL, note TEXT, given_at TEXT NOT NULL);
"""


def minute_number(ts):
    """Whole minutes since 1970: the form in which times are stored."""
    t = pd.Timestamp(ts)
    return int((t.tz_localize("UTC") if t.tzinfo is None else t).timestamp() // 60)


def text(minute):
    return None if minute is None or minute != minute else pd.Timestamp(int(minute) * 60, unit="s").strftime("%Y-%m-%dT%H:%M:%SZ")


def plain(v):
    """NaN to None, numpy numbers to Python numbers."""
    if v is None or (isinstance(v, (float, np.floating)) and v != v) or v is pd.NaT:
        return None
    return v.item() if isinstance(v, np.generic) else v


class Repository:
    def __init__(self, file=None):
        self.file = Path(file) if file else paths.data_dir() / "c03.sqlite"
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.file, check_same_thread=False, timeout=30)
        self.db.row_factory = sqlite3.Row
        with self.lock, self.db:
            self.db.execute("PRAGMA journal_mode=WAL")                 # the API can read while the live engine writes
            self.db.executescript(SCHEMA)

    def close(self):
        self.db.close()

    def _put(self, table, columns, key, rows):
        marks, others = ", ".join("?" * len(columns)), [c for c in columns if c not in key]
        sql = f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({marks}) ON CONFLICT ({', '.join(key)}) DO UPDATE SET " + ", ".join(f"{c} = excluded.{c}" for c in others)
        with self.lock, self.db:
            self.db.executemany(sql, ([plain(r.get(c)) for c in columns] for r in rows))

    def _get(self, sql, *values):
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, values)]

    # minutes ------------------------------------------------------------
    def save_minutes(self, rows):
        self._put("c03_minutes", MINUTE, ("symbol", "ts"), rows)

    def minutes(self, symbol, start, end):
        return self._get("SELECT * FROM c03_minutes WHERE symbol = ? AND ts >= ? AND ts < ? ORDER BY ts", symbol, start, end)

    def minute(self, symbol, at=None):
        """One minute, or the newest."""
        r = self._get("SELECT * FROM c03_minutes WHERE symbol = ? AND ts = ?", symbol, at) if at is not None else self._get("SELECT * FROM c03_minutes WHERE symbol = ? ORDER BY ts DESC LIMIT 1", symbol)
        return r[0] if r else None

    # episodes -----------------------------------------------------------
    def save_episodes(self, rows):
        self._put("c03_episodes", EPISODE, ("alert_id",), rows)

    def replace_period(self, symbol, start, end, minutes, episodes):
        """Everything of a scored period in one step, so a second run leaves no old episode behind."""
        with self.lock, self.db:
            self.db.execute("DELETE FROM c03_minutes WHERE symbol = ? AND ts >= ? AND ts < ?", (symbol, start, end))
            self.db.execute("DELETE FROM c03_episodes WHERE symbol = ? AND start_ts >= ? AND start_ts < ?", (symbol, start, end))
            for table, columns, rows in (("c03_minutes", MINUTE, minutes), ("c03_episodes", EPISODE, episodes)):
                self.db.executemany(f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))})", ([plain(r.get(c)) for c in columns] for r in rows))

    def episodes(self, symbol=None, start=None, end=None):
        """Episodes that touch the range."""
        where, values = ["1 = 1"], []
        for sql, v in (("symbol = ?", symbol), ("start_ts < ?", end), ("(end_ts IS NULL OR end_ts >= ?)", start)):
            if v is not None:
                where.append(sql)
                values.append(v)
        return self._get(f"SELECT * FROM c03_episodes WHERE {' AND '.join(where)} ORDER BY start_ts, symbol", *values)

    def episode(self, alert_id):
        r = self._get("SELECT * FROM c03_episodes WHERE alert_id = ?", alert_id)
        return r[0] if r else None

    # bars of live days (older days are read from the Bar Store) ----------
    def save_bars(self, rows):
        self._put("c03_bars", BAR, ("symbol", "ts"), rows)

    def bars(self, symbol, start, end):
        return self._get("SELECT * FROM c03_bars WHERE symbol = ? AND ts >= ? AND ts < ? ORDER BY ts", symbol, start, end)

    # answers that are slow to compute -------------------------------------
    def answer(self, kind, key, version):
        r = self._get("SELECT body FROM c03_answers WHERE kind = ? AND id = ? AND model_version = ?", kind, key, version)
        return json.loads(r[0]["body"]) if r else None

    def save_answer(self, kind, key, version, body):
        self._put("c03_answers", ("kind", "id", "model_version", "body"), ("kind", "id", "model_version"), [{"kind": kind, "id": key, "model_version": version, "body": json.dumps(body)}])
        return body

    # what people say about an alert ----------------------------------------
    def confirm(self, alert_id, answer, note, given_at):
        self._put("c03_confirmations", ("alert_id", "answer", "note", "given_at"), ("alert_id",), [{"alert_id": alert_id, "answer": answer, "note": note, "given_at": given_at}])

    def confirmations(self, answer=None):
        sql = "SELECT c.alert_id, c.answer, c.note, c.given_at, e.symbol, e.start_ts, e.end_ts FROM c03_confirmations c JOIN c03_episodes e ON e.alert_id = c.alert_id"
        return self._get(sql + (" WHERE c.answer = ?" if answer else "") + " ORDER BY e.start_ts", *([answer] if answer else []))

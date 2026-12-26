"""Training and evaluation windows. A window is named by the position of its newest minute in one long table."""
import numpy as np
import pandas as pd

from c03.common import config
from c03.features import build
from c03.features.trade_features import feature_names
from c03.models import pump_check


class Data:
    """Normalised minutes of all clean days and of the injected days, TRAIN and DEV only, and real pumps for training (version "real")."""

    def __init__(self, folder, versions=("A", "B"), pump_files=()):
        names, tables = feature_names(), []
        last = config.load("splits")["splits"]["DEV"]["end"]
        for symbol in config.load("data")["symbols"]:
            t = pd.read_parquet(folder / f"{symbol}.parquet", filters=[("ts_utc", "<", pd.Timestamp(last, tz="UTC") + pd.Timedelta(days=1))])
            tables.append(t.assign(symbol=symbol, version="", event_id=None, tail=False))
        for v in versions:
            for f in sorted((folder / "injected" / v).glob("*.parquet")):
                tables.append(pd.read_parquet(f).assign(symbol=f.stem.split("_")[0], version=v, stress=False))
        tables += [t.assign(version="real", stress=False, tail=False) for t in pump_check.training_events(pump_files, config.load("models")["data"]["real_pumps"]["event_minutes"])]
        block = np.repeat(np.arange(len(tables)), [len(t) for t in tables])
        self.x = np.concatenate([t[names].to_numpy(np.float32) for t in tables])
        info = pd.concat([t.drop(columns=names) for t in tables], ignore_index=True)
        info["block"] = block
        info["real"] = info["real"].fillna(0).astype("int8") if "real" in info else np.int8(0)
        day, days = pd.factorize(info["ts_utc"].dt.floor("D"))                   # one string object per day keeps memory small
        names_of_days = pd.DatetimeIndex(days).strftime("%Y-%m-%d").to_numpy(object)
        info["date"], info["split"] = names_of_days[day], build.split_of(names_of_days)[day]
        if set(info["split"].unique()) - {"TRAIN", "DEV", ""}:
            raise ValueError("only TRAIN and DEV may be loaded in S3")
        used = info.loc[info.version.isin(versions), ["symbol", "date"]].drop_duplicates()
        info["clean"] = info.version == ""
        for s, d in used.itertuples(index=False):
            info["clean"] &= ~((info.symbol == s) & (day == np.flatnonzero(names_of_days == d)[0]))
        self.info = info
        self._bad = np.r_[0, np.cumsum(np.isnan(self.x).any(axis=1))]
        self._block_start = np.flatnonzero(np.r_[True, np.diff(block) > 0])[block]
        self._before = self._minutes_before(block)
        family = {}
        for v in versions:
            for r in self.events(v).itertuples():
                family[r.event_id] = r.family
        self.family = info["event_id"].map(family).mask(info["real"] == 2, "F1_pump_dump")
        self.pump_coins = set(info.symbol[info.version == "real"].unique())

    def _minutes_before(self, block):
        """Per row: how far to jump so that a stretch reaching out of an injected day goes on in the real minutes before that day."""
        starts = np.flatnonzero(np.r_[True, np.diff(block) > 0])
        jump, i = np.zeros(len(starts), int), self.info
        history = {i.symbol.iat[s]: s for s in starts if i.version.iat[s] == ""}                    # one block of consecutive minutes per symbol
        for k, s in enumerate(starts):
            if i.version.iat[s] not in ("", "real"):
                first = history[i.symbol.iat[s]]
                jump[k] = s - first - (i.ts_utc.iat[s] - i.ts_utc.iat[first]) // pd.Timedelta(minutes=1)
        return jump[block]

    def rows_of(self, ends, minutes):
        """[n, minutes] row numbers of long stretches; an injected day continues in the real minutes before it."""
        ends = np.asarray(ends)
        rows = ends[:, None] + np.arange(1 - minutes, 1)
        return np.where(rows < self._block_start[ends][:, None], rows - self._before[ends][:, None], rows)

    def usable_stretches(self, ends, minutes):
        """Ends of stretches without a missing minute."""
        ends = np.asarray(ends)
        first, start, jump = ends - minutes + 1, self._block_start[ends], self._before[ends]
        out = first < start
        ok = ~out | ((jump > 0) & (first - jump >= 0))
        lo = np.where(out, first - jump, first).clip(0)
        ok &= self._bad[ends + 1] == self._bad[np.where(out, start, first)]
        ok &= ~out | (self._bad[(start - jump).clip(0)] == self._bad[lo])
        return ends[ok]

    def small_coin_minutes(self):
        """Minutes of the small coins on the days before their pump (earlier empty minutes count as usual)."""
        i = self.info
        real = np.flatnonzero((i.version == "real").to_numpy())
        last = np.r_[np.flatnonzero(np.diff(self._block_start) > 0), len(i) - 1]                     # last row of every block
        end = last[np.searchsorted(last, real)]
        return real[real <= end - 1440]

    def events(self, version):
        """Event table of the injected days that are loaded."""
        from c03.common import paths
        i = self.info[self.info.version == version]
        keys = i[["symbol", "date"]].drop_duplicates()
        find = lambda name: next(f for f in (paths.injected_dir(x) / version / "events" / name for x in (False, True)) if f.exists())
        return pd.concat([pd.read_parquet(find(f"{s}_{d}.parquet")) for s, d in keys.itertuples(index=False)], ignore_index=True)

    def usable(self, ends, minutes):
        """Windows that lie inside one block and have no missing minute."""
        ends = np.asarray(ends)
        first = ends - minutes + 1
        ok = first >= self._block_start[ends]
        ok[ok] = self._bad[ends[ok] + 1] == self._bad[first[ok]]
        return ends[ok]

    def windows(self, ends, minutes):
        return self.x[np.asarray(ends)[:, None] + np.arange(1 - minutes, 1)]

    def clean_minutes(self, dates=None, split=None, stress=True):
        i = self.info
        m = i["clean"].to_numpy().copy()
        if split:
            m &= (i["split"] == split).to_numpy()
        if dates is not None:
            m &= i["date"].isin(dates).to_numpy()
        if not stress:
            m &= ~i["stress"].to_numpy(bool)
        return np.flatnonzero(m)

    def _real_rows(self, per_event, drop_family, rng):
        """Minutes of the real pumps (family F1) and some normal minutes of the same coins, event by event."""
        real, parts = self.info["real"].to_numpy(), [np.empty(0, int)]
        at = np.flatnonzero(real)
        for rows in np.split(at, np.flatnonzero(np.diff(self.info["block"].to_numpy()[at])) + 1):
            normal = rows[real[rows] == 1]
            parts.append(np.sort(rng.choice(normal, min(per_event, len(normal)), replace=False)))
            if drop_family != "F1_pump_dump":
                parts.append(rows[real[rows] == 2])
        return np.concatenate(parts)

    def training_set(self, days, minutes, version, seed=0, drop_family=None, supervised=True, clean_dates=None, stress=True):
        """(ends, label, weight, date). `days` = injected dates; clean minutes come from `clean_dates` (default: TRAIN).
        `stress`: clean minutes of the most volatile hours count as normal examples of the supervised models."""
        cfg, i = config.load("models")["data"], self.info
        rng = np.random.default_rng([seed, 7])
        base = self.clean_minutes(clean_dates, None if clean_dates is not None else "TRAIN", stress=supervised and stress)
        n = cfg["normal_windows"] if supervised else cfg["autoencoder_windows"]
        normal = self.usable(np.sort(rng.choice(base, min(int(n * 1.1), len(base)), replace=False)), minutes)
        normal = np.sort(rng.permutation(normal)[:n])
        if not supervised:
            return normal, None, None, i["date"].to_numpy()[normal]
        rows = np.flatnonzero(((i.version == version) & i.date.isin(days)).to_numpy())
        event = i["event_id"].notna().to_numpy()
        near = pd.Series(event).groupby(i["block"]).transform(lambda s: s.astype(int).rolling(minutes, min_periods=1).max()).to_numpy(bool)
        skip = (near | i["tail"].to_numpy(bool)) & ~event
        if drop_family:
            skip |= (self.family == drop_family).to_numpy()
        rows = self.usable(rows[~skip[rows]], minutes)
        ends = np.r_[rows, normal, self._real_rows(cfg["real_pumps"]["normal_minutes_per_event"], drop_family, rng)]
        y = event[ends].astype(np.float32)
        size = i["event_id"].iloc[ends].map(pd.Series(i["event_id"].iloc[ends][y == 1]).value_counts()).to_numpy(float)
        w = np.where(y == 1, 1 / np.where(y == 1, size, 1), 1.0)
        p = cfg["positive_share"]
        w[y == 1] *= p / w[y == 1].sum()
        w[y == 0] *= (1 - p) / w[y == 0].sum()
        return ends, y, (w * len(w)).astype(np.float32), i["date"].to_numpy()[ends]

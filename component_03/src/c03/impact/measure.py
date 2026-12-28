"""Impact and recovery of one event against what is usual for this coin and this hour (protocol R1)."""
import numpy as np
import pandas as pd

from c03.common import config

DAY = 1440


def cfg():
    return config.load("impact")


def indicators(bars, book=None):
    """[minutes, indicators] from the bars of consecutive minutes; NaN where nothing was traded. `book`: optional spread and depth per minute."""
    close = bars["close"].to_numpy(float)
    out = pd.DataFrame({"volatility": np.sqrt(bars["rv_1s"].to_numpy(float)), "volume": bars["volume"].to_numpy(float), "price_move": np.abs(np.diff(np.log(close), prepend=np.nan))})
    out.loc[~bars["has_trades"].to_numpy(bool)] = np.nan
    if book is not None:
        out["spread"], out["depth"] = book["spread"].to_numpy(float), 1 / book["depth"].to_numpy(float)              # less depth = more disturbed
    return out


def usual_for_the_hour(x):
    """Factor per minute: how busy is this half hour of the day, compared with the whole day? Middle value of the days before. x starts at midnight."""
    c = cfg()["usual"]
    n = DAY // c["bucket_minutes"]
    days = -(-len(x) // DAY)
    full = np.full((days * DAY, x.shape[1]), np.nan)
    full[: len(x)] = x
    out = np.empty_like(full)
    for k in range(x.shape[1]):
        by_bucket = pd.DataFrame(full[:, k].reshape(days * n, -1)).mean(axis=1).to_numpy().reshape(days, n)
        share = by_bucket / pd.DataFrame(by_bucket).mean(axis=1).to_numpy()[:, None]
        known = pd.DataFrame(share).shift(1).rolling(c["days"], min_periods=c["min_days"]).median().to_numpy()
        out[:, k] = np.repeat(np.where(known > 0, known, 1.0).ravel(), c["bucket_minutes"])
    return out[: len(x)]


class Series:
    """All indicators of one coin without their daily pattern, ready for many events."""

    def __init__(self, times, x, alert, scored=None):
        """times: consecutive minutes from a midnight; alert: ALERT minutes; scored: minutes with a score."""
        self.names, self.times = list(x.columns), pd.DatetimeIndex(times)
        if self.times[0] != self.times[0].normalize() or (np.diff(self.times.asi8) != np.diff(self.times.asi8)[:1]).any():
            raise ValueError("minutes must be consecutive and start at midnight")
        raw = x.to_numpy(float)
        self.plain = raw / usual_for_the_hour(raw)
        self.smooth = pd.DataFrame(self.plain).rolling(cfg()["smooth_minutes"], min_periods=cfg()["smooth_minutes"] // 2 + 1).mean().to_numpy()
        self.alert = np.asarray(alert, bool)
        self.scored = np.ones(len(raw), bool) if scored is None else np.asarray(scored, bool)
        total = np.cumsum(np.r_[np.zeros((1, raw.shape[1])), np.nan_to_num(self.plain)], axis=0)
        count = np.cumsum(np.r_[np.zeros((1, raw.shape[1])), ~np.isnan(self.plain)], axis=0)
        self._total, self._count = total, count

    def baseline(self, start, length):
        """Mean of the `length` minutes that end `buffer` minutes before `start` (a number or an array); NaN if less than half of them are known."""
        hi = np.asarray(start) - cfg()["baseline"]["buffer_minutes"]
        lo = hi - length
        ok = lo >= 0
        lo, hi = np.where(ok, lo, 0), np.where(ok, hi, 0)
        n = self._count[hi] - self._count[lo]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(n >= length / 2, (self._total[hi] - self._total[lo]) / n, np.nan)

    def event(self, start, end, length, tolerance=None, k=None):
        """Facts of one event: level, peak, recovery per indicator and of all together. `end` is its last minute."""
        c = cfg()
        r, base = c["recovery"], self.baseline(start, length)
        tolerance, k = tolerance or r["tolerance"], k or r["k_minutes"]
        base = np.where(base > 0, base, np.nan)
        last = min(end + r["horizon_minutes"], len(self.smooth) - 1)
        ratio = self.smooth[start:last + 1] / base
        after = np.arange(end + 1, last + 1)
        stop = np.flatnonzero(self.alert[after] | ~self.scored[after])
        seen = int(stop[0]) if len(stop) else len(after)                                       # minutes after the event that can be judged
        upto = min(end - start + 1 + c["peak_after_minutes"], end - start + 1 + seen)
        out, window = {}, c["smooth_minutes"]
        calm = ratio[end - start + window:end - start + 1 + seen] <= 1 + tolerance               # row i: the mean of the minutes i .. i + window - 1 after the event
        main = [i for i, n in enumerate(self.names) if n in c["indicators"]]
        with np.errstate(all="ignore"):
            for i, n in enumerate(self.names):
                inside = ratio[: end - start + 1, i]
                out[f"level_{n}"] = float(np.nanmean(inside)) if np.isfinite(inside).any() else np.nan
                peak = ratio[:upto, i]
                out[f"peak_{n}"] = float(np.nanmax(peak)) if np.isfinite(peak).any() else np.nan
                out[f"minutes_{n}"], out[f"recovered_{n}"] = first_run(calm[:, i], k, seen)
        out["minutes"], out["recovered"] = first_run(calm[:, main].all(axis=1), k, seen)
        if not np.isfinite(base[main]).all():
            out["minutes"], out["recovered"] = np.nan, False
        return out


def first_run(calm, k, seen):
    """(minutes until the first of k calm minutes in a row, True), or (minutes seen, False)."""
    if len(calm) >= k:
        run = np.convolve(calm, np.ones(k, int), "valid") == k
        if run.any():
            return int(run.argmax()), True
    return seen, False


def controls(rng, series, starts, ends, length):
    """For every event up to `per_event` quiet moments that match its coin, half hour of the day, kind of day and third of baseline volatility."""
    c, n = cfg()["controls"], len(series.alert)
    quiet = c["quiet_minutes"]
    near = np.convolve(series.alert | ~series.scored, np.ones(2 * quiet + 1), "same") > 0
    base = series.baseline(np.arange(n), length)[:, series.names.index("volatility")]
    third = np.digitize(base, np.nanquantile(base, [1 / 3, 2 / 3])).astype(float)
    third[np.isnan(base)] = np.nan
    bucket = np.arange(n) % DAY // cfg()["usual"]["bucket_minutes"]
    weekend = series.times.day_of_week.to_numpy() >= 5
    group = pd.Series(np.arange(n)).groupby([bucket, weekend, third]).indices
    out = []
    for s, e in zip(starts, ends):
        pool = group.get((bucket[s], weekend[s], third[s]), np.empty(0, int))
        pool = pool[(pool + (e - s) + quiet < n)]
        pool = pool[~near[pool] & ~near[pool + (e - s)]]
        out.append(np.sort(rng.choice(pool, min(c["per_event"], len(pool)), replace=False)) if len(pool) else np.empty(0, int))
    return out


def pseudo_events(rng, series, lengths, count):
    """Random quiet moments with the lengths of real events."""
    quiet = cfg()["controls"]["quiet_minutes"]
    near = np.convolve(series.alert | ~series.scored, np.ones(2 * quiet + 1), "same") > 0
    first = cfg()["usual"]["min_days"] * DAY
    pool = np.flatnonzero(~near[:-quiet * 2])
    pool = pool[pool >= first]
    starts = np.sort(rng.choice(pool, min(count, len(pool)), replace=False))
    ends = starts + rng.choice(lengths, len(starts)) - 1
    ok = ~near[np.minimum(ends, len(near) - 1)] & (ends < len(near) - quiet)
    return starts[ok], ends[ok]


def impact_levels(size, earlier=None):
    """low, medium or high: place among the earlier alerts; None while there are too few."""
    c, out, before = cfg(), [], list(earlier) if earlier is not None else []
    for v in size:
        if len(before) < c["min_earlier_alerts"] or not np.isfinite(v):
            out.append(None)
        else:
            place = 100 * np.mean(np.asarray(before) < v)
            out.append("high" if place >= c["impact_level_percentiles"]["high"] else "medium" if place >= c["impact_level_percentiles"]["medium"] else "low")
        if np.isfinite(v):
            before.append(v)
    return out

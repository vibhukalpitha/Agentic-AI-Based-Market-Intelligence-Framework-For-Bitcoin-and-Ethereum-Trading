import io
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

pytest.importorskip("numba")

from c03.common import paths
from c03.orderbook import build, rebuild

START = pd.Timestamp("2026-01-05", tz="UTC").value


def message(second, *levels, kind="update", number=1):
    """Rows of one message: (side, price, quantity)."""
    return [(START + int(second * 1e9), kind, number, number, s, f"{p:.8f}", f"{q:.8f}") for s, p, q in levels]


def packed(rows, wrap=False):
    f = io.BytesIO()
    pd.DataFrame(rows, columns=["received_time", "event_type", "first_update_id", "final_update_id", "side", "price", "quantity"]).to_parquet(f)
    return pa.compress(f.getvalue(), "zstd", asbytes=True) if wrap else f.getvalue()


def hour(rows, **k):
    b = rebuild.read(packed(rows))
    book = rebuild.Book(100_000)
    return book, pd.DataFrame(book.hour(b, START, **k), columns=rebuild.columns())


def test_depth_flow_and_largest_level_by_hand():
    rows = message(0.1, ("bid", 999.99, 1), ("ask", 1000.01, 2)) + message(1.2, ("bid", 999.80, 5)) + message(2.5, ("bid", 999.80, 0), ("ask", 1000.01, 1.5)) + message(3.5, ("ask", 1000.02, 1), ("ask", 1000.01, 0))
    _, t = hour(rows)
    assert (t.bid[0], t.ask[0], t.messages[0]) == (99_999, 100_001, 1)
    assert t["depth_bid_0.5"][0] == 1 and t["depth_ask_0.5"][0] == 2
    assert t["depth_bid_2"][1] == 5 and t["added_bid_2"][1] == 5 and t.largest_bid[1] == 5 and t.largest_bid_bp[1] == pytest.approx(2.0, abs=0.01)
    assert t["taken_bid_2"][2] == 5 and t["taken_ask_0.5"][2] == 0.5 and t["added_bid_2"][2] == 0 and t.largest_bid[2] == 1
    assert t.ask[3] == 100_002 and t.best_moves[3] == 1 and t.best_moves[2] == 0
    assert t.iloc[4:]["messages"].sum() == 0 and t.ask.iloc[-1] == 100_002           # the book stays as it is without messages


def test_a_level_that_vanished_unseen_is_removed():
    rows = message(0.1, ("bid", 1000.00, 1), ("ask", 1000.01, 1)) + message(1.1, ("ask", 999.98, 1), ("bid", 999.97, 1))
    book, t = hour(rows)
    assert (t.bid[1], t.ask[1]) == (99_997, 99_998) and book.removed == 1


def test_snapshot_starts_a_new_book_only_when_asked():
    rows = message(0.1, ("bid", 999.90, 7), ("ask", 1000.10, 7)) + message(1.1, ("bid", 999.99, 1), ("ask", 1000.01, 1), kind="snapshot") + message(2.1, ("bid", 999.98, 1))
    assert hour(rows)[1].bid[2] == 99_998 and hour(rows, use_snapshot=True)[1].bid[2] == 99_999
    assert hour(rows, use_snapshot=True)[1]["depth_bid_2"][2] == 0


def test_rebuilt_book_equals_a_simple_one():
    rng, rows, book = np.random.default_rng(0), [], {"bid": {}, "ask": {}}
    want = []
    for k in range(3000):
        side, far = ("bid", "ask")[rng.integers(2)], rng.integers(1, 250)
        price, q = 100_000 + (-far if side == "bid" else far), float(rng.integers(0, 4))
        rows += message(k / 10 + 0.05, (side, price / 100, q), number=k)
        book[side][price] = q
        if k % 10 == 9:
            alive = {s: {p: q for p, q in book[s].items() if q} for s in book}
            b, a = max(alive["bid"], default=np.nan), min(alive["ask"], default=np.nan)
            middle = (a + b) / 2
            want.append([b, a, sum(q for p, q in alive["bid"].items() if (middle - p) / middle <= 20e-4), sum(q for p, q in alive["ask"].items() if (p - middle) / middle <= 20e-4)])
    _, t = hour(rows)
    got = np.c_[t.bid, t.ask, t.filter(like="depth_bid").sum(axis=1, skipna=False), t.filter(like="depth_ask").sum(axis=1, skipna=False)][:300]
    np.testing.assert_allclose(got, np.array(want))
    assert rebuild.missing_messages(rebuild.read(packed(rows))) == 0
    assert rebuild.missing_messages(rebuild.read(packed(rows[:1500] + rows[1501:]))) == pytest.approx(1 / 2998)


def test_plan_is_fixed_and_covers_all_splits():
    p = build.plan()
    assert p == build.plan() and len(p) == 90 and [d[0] for d in p] == sorted(d[0] for d in p)
    n = pd.Series([build.split_of(d[0]) for d in p]).value_counts()
    assert n["TRAIN"] > 50 and n["TUNE"] >= 9 and n["TEST"] >= 18


def test_shorter_numbers_stay_close():
    x = np.r_[0.0, np.nan, np.random.default_rng(0).lognormal(0, 5, 1000)]
    y = build.shorter(x)
    assert y[0] == 0 and np.isnan(y[1]) and np.abs(y[2:] / x[2:] - 1).max() < 0.0003


def test_a_day_is_built_and_an_incomplete_day_is_replaced(tmp_path, monkeypatch):
    monkeypatch.setenv("C03_DATA_DIR", str(tmp_path))

    class Answer:
        def __init__(self, status, content=b""):
            self.status_code, self.content = status, content

    def get(url, params, timeout):
        _, date, h, _ = params["file"].split("/")
        if date == "2026-01-03" and h == "05":
            return Answer(404)
        at = pd.Timestamp(date, tz="UTC").value + int(h) * rebuild.HOUR
        rows = [(at + s * 10**9 + 1, "update", s, s, side, f"{p:.8f}", "1.0") for s in range(3600) for side, p in (("bid", 999.99), ("ask", 1000.01))]
        return Answer(200, packed(rows, wrap=True))

    monkeypatch.setattr(build.requests, "get", get)
    monkeypatch.setenv("C03_CFG__ORDERBOOK__REQUESTS_PER_MINUTE", "1000000")
    m = build.build_part(("BTCUSDT", ["2026-01-03", "2026-01-05"]))
    assert m["date"] == "2026-01-05" and m["split"] == "TRAIN" and m["seconds_with_book"] == 1 and m["missing_messages"] == 0
    f = build.file_of("BTCUSDT", "2026-01-05")
    assert build.facts(f) == {k: v for k, v in m.items() if k != "seconds"} and json.dumps(build.facts(f))
    t = pd.read_parquet(f)
    assert len(t) == 86400 and t.columns.tolist() == ["ts_utc", *rebuild.columns()] and t.messages.sum() == 86400
    monkeypatch.setenv("C03_CFG__ORDERBOOK__TICK", "0.1")
    assert build.facts(f) is None and paths.data_dir() == tmp_path

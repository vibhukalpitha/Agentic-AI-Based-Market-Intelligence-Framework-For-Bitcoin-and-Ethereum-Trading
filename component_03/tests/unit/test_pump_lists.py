"""Three lists of pumps as one (protocol V2, "More lists"). Made-up rows only."""
import pandas as pd
import pytest

from c03.synth import pumps
from c03.validate import lists


def rows(*r):
    return pd.DataFrame([(s, pd.Timestamp(t, tz="UTC"), n) for s, t, n in r], columns=["symbol", "at", "source"])


def test_one_pump_in_several_lists_counts_once():
    t = lists.merge(rows(("AAA", "2019-08-01 17:00", "sapienza"), ("AAA", "2019-08-01 17:03:10", "hu"), ("AAA", "2019-08-01 16:40", "pumpsense"), ("BBB", "2019-08-01 17:00:20", "hu"), ("BBB", "2019-08-01 17:00:50", "hu"),
                         ("BBB", "2019-08-01 17:02", "pumpsense"), ("AAA", "2019-08-03 17:00", "hu"), ("AAA", "2019-08-09 17:00", "hu")))
    got = [(x.symbol, str(x.at)[:16], x.lists, x.alone) for x in t.itertuples()]
    assert got == [("AAA", "2019-08-01 17:00", "sapienza+hu+pumpsense", True), ("AAA", "2019-08-03 17:00", "hu", False), ("AAA", "2019-08-09 17:00", "hu", True), ("BBB", "2019-08-01 17:01", "hu+pumpsense", True)]


def test_later_pumps_are_refused(monkeypatch):
    r = rows(("AAA", "2019-06-29 17:00", "hu"), ("AAA", "2019-07-01 17:00", "hu"), ("BBB", "2019-07-05 09:05", "hu"), ("CCC", "2021-07-05 09:05", "hu"))
    monkeypatch.setattr(lists, "READERS", {n: (lambda n=n: r[r["source"] == n]) for n in lists.READERS})
    t, series = lists.events("2019-07-01", "2019-12-31", "extra")
    assert t[["pair", "date", "announced_minute"]].values.tolist() == [["BBBBTC", "2019-07-05", 545]] and series == 1             # AAA had a pump two days before
    with pytest.raises(ValueError, match="stay closed"):
        lists.events("2019-07-01", "2020-01-05", "extra")
    assert lists.hold_out()[0]["pair"].tolist() == ["CCCBTC"]


def test_every_list_is_read_in_utc_and_for_binance_and_btc_only(monkeypatch):
    monkeypatch.setattr(pumps, "_table", lambda: pd.DataFrame({"symbol": ["AAA", "BBB"], "date": ["2019-08-01"] * 2, "hour": ["17:00", "18:00"], "exchange": ["binance", "yobit"]}))
    assert lists.sapienza()[["symbol", "at"]].values.tolist() == [["AAA", pd.Timestamp("2019-08-01 17:00", tz="UTC")]]
    monkeypatch.setattr(lists, "fetch", lambda *a: "channel_id\tsession_id\tcoin\texchange\tpair\ttimestamp\n1\t1\tAAA\tbinance\tBTC\t2019-08-01 17:00:05+00:00\n1\t2\tBBB\tbinance\tUSDT\t2019-08-01 17:00:05+00:00\n1\t3\tCCC\tyobit\tBTC\t2019-08-01 17:00:05+00:00\n")
    assert lists.hu()["symbol"].tolist() == ["AAA"]
    text = 'date,text,Pump,Exchange,Coin,Notes\n2019-08-01T19:00:05,"two\nlines",1.0,Binance,aaa/btc,\n2019-08-02T19:00:05,x,1,binance,bbb/btc,CANCELLED\n2019-08-03T19:00:05,x,,,,\n2019-08-04T19:00:05,x,1,yobit,ccc/btc,\n'
    monkeypatch.setattr(lists, "fetch", lambda name, file: text if file == "chat_data/Hit Pump Angels/result11.csv" else text.split("\n")[0] + "\n")
    assert lists.pumpsense().values.tolist() == [["AAA", pd.Timestamp("2019-08-01 17:00:05", tz="UTC"), "pumpsense"]]

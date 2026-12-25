"""Files on disk: build a day, resume, verify, pack, and the laptop download guard."""
import json
import os
import shutil
import zipfile

import pandas as pd
import pytest

from c03 import cli
from c03.common.hashing import sha256_file
from c03.data import barstore
from conftest import DATE, make_klines, make_trades, write_zip


@pytest.fixture
def built(tmp_path):
    """A store with one finished day."""
    trades = make_trades()
    t = write_zip(trades, tmp_path / "t.zip")
    k = write_zip(make_klines(trades), tmp_path / "k.zip", header=True)
    store = tmp_path / "store"
    assert cli.main(["barstore", "day", "--date", DATE, "--store", str(store), "--local-trades", str(t), "--local-klines", str(k)]) == 0
    return store


def verify(store, *extra):
    return cli.main(["barstore", "verify", "--store", str(store), *extra])


def add_record(store, date, **change):
    rec = barstore.read_manifest(store)[("BTCUSDT", DATE)]
    barstore.log_manifest(store, {**rec, "date": date, **change})


def test_day_is_written_and_verified(built):
    p1m, p1s = barstore.paths(built, "BTCUSDT", DATE)
    minute, sec = pd.read_parquet(p1m), pd.read_parquet(p1s)
    assert minute.shape == (1440, 49) and sec.n_trades.sum() == minute.n_trades.sum() == 4000
    cc = barstore.read_manifest(built)[("BTCUSDT", DATE)]["crosscheck"]
    assert cc["n_trades_equal_share"] == cc["close_equal_share"] == 1.0 and cc["minutes_lost"] == 0
    assert verify(built) == 0


def test_verify_fails_on_empty_store(tmp_path):
    assert verify(tmp_path) == 2


def test_verify_fails_on_unfinished_last_day(built):
    add_record(built, "2024-05-02", status="process_error")
    assert verify(built) == 2


def test_verify_fails_on_days_never_built(built):
    assert verify(built, "--start", DATE, "--end", "2024-05-02") == 2
    assert verify(built, "--symbols", "BTCUSDT", "ETHUSDT") == 2


def test_verify_fails_on_missing_file(built):
    p1m, _ = barstore.paths(built, "BTCUSDT", DATE)
    os.remove(p1m)
    assert verify(built) == 2


@pytest.mark.parametrize("part, change", [
    ("qc", {"bad_values": 1}), ("crosscheck", {"minutes_lost": 2}),
    ("crosscheck", {"mismatch_minutes": 1, "mismatch_list": ["00:01"]})])
def test_verify_fails_on_bad_day(built, part, change):
    rec = barstore.read_manifest(built)[("BTCUSDT", DATE)]
    add_record(built, DATE, **{part: {**rec[part], **change}})
    assert verify(built) == 2


@pytest.mark.parametrize("minutes, code", [(["04:59", "05:00"], 0), (["04:59"], 2), (["04:59", "05:00", "05:01"], 2)])
def test_verify_accepts_only_the_documented_minutes(built, monkeypatch, minutes, code):
    monkeypatch.setenv("C03_CFG__DATA__BAR_STORE__KNOWN_KLINE_DIFFERENCES", '{BTCUSDT: {"2024-05-01": {minutes: ["04:59", "05:00"], reason: test}}}')
    cc = barstore.read_manifest(built)[("BTCUSDT", DATE)]["crosscheck"]
    add_record(built, DATE, crosscheck={**cc, "mismatch_minutes": len(minutes), "mismatch_list": minutes})
    assert verify(built) == code


@pytest.mark.parametrize("field, change", [("open", 0.01), ("high", 0.01), ("low", -0.01), ("close", 0.01), ("n_trades", 1), ("volume", 0.01)])
def test_crosscheck_sees_a_one_cent_difference(tmp_path, field, change):
    trades = make_trades()
    kl = make_klines(trades)
    kl.loc[1, {"open": 1, "high": 2, "low": 3, "close": 4, "volume": 5, "n_trades": 8}[field]] += change
    minute, _, _ = barstore.compute_bars(trades, DATE, "BTCUSDT")
    cc = barstore.crosscheck(minute, barstore.read_klines(write_zip(kl, tmp_path / "k.zip")))
    assert (cc["mismatch_minutes"], cc["mismatch_list"]) == (1, ["00:01"])


def test_recheck_updates_days_from_the_older_check(built, tmp_path, monkeypatch):
    cc = barstore.read_manifest(built)[("BTCUSDT", DATE)]["crosscheck"]
    add_record(built, DATE, crosscheck={k: v for k, v in cc.items() if k != "ohlc_equal_share"})
    assert verify(built) == 2
    assert cli.main(["barstore", "recheck", "--store", str(built)]) == 3          # laptop: blocked

    def fake_get(url, dest):
        shutil.copy(tmp_path / "k.zip", dest)
        return 200

    class Reply:
        text = sha256_file(tmp_path / "k.zip") + "  k.zip"
        raise_for_status = staticmethod(lambda: None)

    monkeypatch.setattr(barstore, "http_download", fake_get)
    monkeypatch.setattr("requests.get", lambda *a, **k: Reply)
    assert cli.main(["barstore", "recheck", "--store", str(built), "--raw-dir", str(tmp_path), "--allow-download"]) == 0
    assert verify(built) == 0


def test_lost_minute_is_noticed(built, tmp_path):
    trades = make_trades()
    minute, _, _ = barstore.compute_bars(trades[(trades.time // 60_000) != trades.time.iloc[-1] // 60_000], DATE, "BTCUSDT")
    kl = barstore.read_klines(tmp_path / "k.zip")
    assert barstore.crosscheck(minute, kl)["minutes_lost"] == 1


def test_older_single_manifest_is_read_first(built):
    old = {"symbol": "BTCUSDT", "date": DATE, "status": "process_error"}
    (built / "manifest" / "days.jsonl").write_text(json.dumps(old) + "\n" + json.dumps({**old, "date": "2024-04-30"}) + "\n")
    man = barstore.read_manifest(built)
    assert man[("BTCUSDT", DATE)]["status"] == "ok" and man[("BTCUSDT", "2024-04-30")]["status"] == "process_error"


def test_run_skips_finished_days_and_reports_failures(built, tmp_path, monkeypatch):
    asked = []

    def fake_fetch(raw, symbol, date):
        asked.append(date)
        assert raw.startswith(str(tmp_path / "scratch"))
        return {"symbol": symbol, "date": date, "checks": {}, "status": "download_error", "error": "offline"}

    monkeypatch.setattr(barstore, "fetch_day", fake_fetch)
    (tmp_path / "scratch").mkdir()
    keep = tmp_path / "scratch" / "mine.txt"
    keep.write_text("x")
    code = cli.main(["barstore", "run", "--symbols", "BTCUSDT", "--start", DATE, "--end", "2024-05-02", "--store", str(built),
                     "--raw-dir", str(tmp_path / "scratch"), "--min-free-gb", "0", "--allow-download"])
    assert (code, asked) == (2, ["2024-05-02"])
    assert keep.exists()          # only our own temporary folder is deleted


def test_laptop_download_is_blocked_by_default(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(barstore, "fetch_day", lambda *a: pytest.fail("download started"))
    assert cli.main(["barstore", "run", "--store", str(tmp_path)]) == 3
    assert cli.main(["barstore", "day", "--date", DATE, "--store", str(tmp_path)]) == 3
    assert "GB" in capsys.readouterr().out


def test_colab_may_download(monkeypatch):
    a = barstore.build_parser().parse_args(["run", "--store", "x"])
    assert not barstore.download_allowed(a)
    monkeypatch.setenv("C03_RUNTIME", "colab")
    assert barstore.download_allowed(a)


def test_pack_holds_minutes_only(built, tmp_path):
    out = tmp_path / "bars_1m.zip"
    assert cli.main(["pack-1m", "--store", str(built), "--out", str(out)]) == 0
    names = zipfile.ZipFile(out).namelist()
    assert f"barstore_v2/bars_1m/BTCUSDT/2024/BTCUSDT_{DATE}.parquet" in names
    assert not any("bars_1s" in n for n in names)

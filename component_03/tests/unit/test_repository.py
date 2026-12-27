from c03.store.repository import Repository, minute_number, text


def minute(ts, state="NORMAL", score=80.0):
    return {"symbol": "BTCUSDT", "ts": ts, "state": state, "integrity_score": score, "p_value": 0.4, "evidence_level": "LIMITED", "checks": 8, "source": "trades", "model_version": "v"}


def episode(key, a, b):
    return {"alert_id": key, "symbol": "BTCUSDT", "start_ts": a, "end_ts": b, "state": "ALERT", "lowest_score": 3.0, "evidence_level": "STRONG", "model_version": "v"}


def test_times_are_utc_minutes():
    assert text(minute_number("2026-09-02T12:29:00Z")) == "2026-09-02T12:29:00Z" == text(minute_number("2026-09-02 17:59+05:30")) and text(None) is None


def test_rows_are_stored_changed_and_read_again(tmp_path):
    r = Repository(tmp_path / "a.sqlite")
    r.save_minutes([minute(k) for k in range(10)] + [minute(3, "NO_DATA", float("nan"))])
    assert r.minute("BTCUSDT")["ts"] == 9 and r.minute("BTCUSDT", 3)["integrity_score"] is None and r.minute("BTCUSDT", 77) is None
    assert [m["ts"] for m in r.minutes("BTCUSDT", 2, 5)] == [2, 3, 4]
    r.save_episodes([episode("a", 1, 2), episode("b", 5, None)])
    assert [e["alert_id"] for e in r.episodes(start=2, end=5)] == ["a"] and [e["alert_id"] for e in r.episodes("BTCUSDT", 3, 9)] == ["b"]
    r.save_episodes([episode("b", 5, 8)])
    assert r.episode("b")["end_ts"] == 8 and len(r.episodes()) == 2
    r.confirm("a", "normal", "news", "now")
    r.confirm("a", "manipulation", "", "later")
    assert [(c["alert_id"], c["start_ts"]) for c in r.confirmations("manipulation")] == [("a", 1)] and r.confirmations("normal") == []
    r.close()


def test_a_second_publication_replaces_the_first(tmp_path):
    r = Repository(tmp_path / "a.sqlite")
    r.replace_period("BTCUSDT", 0, 10, [minute(k) for k in range(10)], [episode("old", 4, 5)])
    r.replace_period("BTCUSDT", 0, 10, [minute(k, "WATCH") for k in range(5)], [episode("new", 1, 1)])
    assert len(r.minutes("BTCUSDT", 0, 99)) == 5 and [e["alert_id"] for e in r.episodes()] == ["new"]
    r.save_answer("explain", "x", "v1", {"a": 1})
    assert r.answer("explain", "x", "v1") == {"a": 1} and r.answer("explain", "x", "v2") is None
    r.close()

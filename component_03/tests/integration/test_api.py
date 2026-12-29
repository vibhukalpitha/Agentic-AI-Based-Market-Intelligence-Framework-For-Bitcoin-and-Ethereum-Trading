"""Contract v1.1 over HTTP and WebSocket, and the live engine minute by minute, on the made-up market."""
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from c03 import cli
from c03.common import config
from c03.common.paths import COMPONENT_ROOT

START, END = "2024-01-17T00:00:00Z", "2024-01-25T00:00:00Z"


@pytest.fixture
def service(small, frozen):
    from c03.engine.service import Service
    from c03.store.repository import Repository
    if not (small / "c03.sqlite").exists():
        assert cli.main(["publish"]) == 0
    s = Service(Repository())
    yield s
    s.repo.close()


@pytest.fixture
def client(service):
    from c03.api.app import create_app
    with TestClient(create_app(service), raise_server_exceptions=False) as c:
        c.base = config.load("api")["rest_prefix"]
        c.ask = lambda route, **q: c.get(c.base + route, params=q)
        yield c


def test_openapi_is_the_stored_contract(client):
    live = client.ask("/openapi.json").json()
    got = {p: {m: {"parameters": sorted((x["name"], x["required"]) for x in o.get("parameters", [])), "body": "requestBody" in o} for m, o in ops.items()} for p, ops in live["paths"].items()}
    got = json.loads(json.dumps(got))
    file = COMPONENT_ROOT / "tests" / "contract" / "openapi_v1.json"
    assert got == json.loads(file.read_text()), "a route changed: that needs a new contract version"
    assert {p.removeprefix(client.base) for p in got} == set(config.load("api")["routes"])


def test_every_route_answers_in_the_agreed_form(client):
    assert client.ask("/health").json() == {"status": "ok", "version": "0.1.0", "contract_version": "1.1", "live": False}
    alerts = client.ask("/alerts", start=START, end=END).json()["items"]
    assert len(alerts) > 3 and set(alerts[0]) == {"alert_id", "symbol", "start", "end", "state", "lowest_score", "evidence_level", "recovered", "recovery_minutes", "impact_level"}
    a = next(x for x in alerts if x["start"] > "2024-01-20")
    q = {"symbol": a["symbol"], "at": a["start"]}
    m = client.ask("/status", **q).json()
    assert m["state"] == "ALERT" and 0 <= m["integrity_score"] < 40 and set(m) == {"symbol", "ts", "state", "integrity_score", "p_value", "source"} and m["ts"] == a["start"]
    r = client.ask("/reliability", **q).json()
    assert r["decision"] == "abnormal" and set(r["checks"]) == {"rare", "lasting", "models_agree", "data_clean"}
    e = client.ask("/explain", **q).json()
    assert {g["id"] for g in e["groups"]} == {"trade_flow", "volume_rush", "price_move"} and e == client.ask("/explain", **q).json()
    s = client.ask("/similar", **q, k=3).json()["items"]
    assert len(s) == 3 and all(x["end"] < a["start"] and set(x["followed"]) == {"return", "volatility", "recovery_minutes"} for x in s)
    i = client.ask("/impact", alert_id=a["alert_id"]).json()
    assert [x["id"] for x in i["indicators"]] == ["volatility", "volume", "price_move"] and i["indicators"][0]["series"][0]["minute"] == -60
    assert i["recovered"] == a["recovered"] and i["recovery_minutes"] == a["recovery_minutes"]
    s = client.ask("/impact/summary", symbol=a["symbol"]).json()
    assert s["n_alerts"] == sum(x["symbol"] == a["symbol"] for x in alerts) and len(s["curve"]) == 121 and set(s["share_recovered"]) == {"15", "30", "60"}
    d = client.ask("/day", symbol=a["symbol"], date=a["start"][:10]).json()
    assert len(d["minutes"]) == 1440 and a["alert_id"] in [x["alert_id"] for x in d["episodes"]]
    b = client.ask("/bars", symbol="ETHUSDT", start="2024-01-20T23:58:00Z", end="2024-01-21T00:02:00Z").json()["items"]
    assert [x["ts"][11:16] for x in b] == ["23:58", "23:59", "00:00", "00:01"] and set(b[0]) == {"ts", "open", "high", "low", "close", "volume", "n_trades"}
    assert {"model_version", "config_hash", "trained_until", "limitations"} == set(client.ask("/model-info").json())
    c = client.post(client.base + "/confirm", json={"alert_id": a["alert_id"], "answer": "manipulation"})
    assert c.json() == {"alert_id": a["alert_id"], "answer": "manipulation"}


def test_an_alert_gets_the_name_of_a_pattern_once_names_are_released(client, monkeypatch):
    from c03.models.base import write_json
    from c03.pattern import namer, study
    monkeypatch.setenv("C03_CFG__PATTERN__TREES__ROUNDS", "5")
    (study.folder() / "frozen.json").unlink(missing_ok=True)
    alerts = [a["alert_id"] for a in client.ask("/alerts", start="2024-01-20T00:00:00Z", end=END).json()["items"]]
    assert client.ask("/pattern", alert_id=alerts[0]).status_code == 503
    study.fit(*study.training_table()).save(study.folder() / study.settings(), {})
    write_json(study.folder(), "frozen.json", {"settings": study.settings(), "alpha": 0.2})
    for a in alerts[:5]:
        r = client.ask("/pattern", alert_id=a).json()
        assert set(r) == {"alert_id", "pattern", "label", "at"} and r["label"] == namer.label(r["pattern"]) and client.ask("/status", symbol=a[:7], at=r["at"]).json()["state"] == "ALERT"
        assert r == client.ask("/pattern", alert_id=a).json()
    assert client.ask("/pattern", alert_id="x").status_code == 404
    (study.folder() / "frozen.json").unlink()


def test_no_data_has_no_numbers(client):
    items = client.ask("/windows", symbol="BTCUSDT", start=START, end=END).json()["items"]
    empty = [x for x in items if x["state"] == "NO_DATA"]
    assert len(items) == 8 * 1440 and empty and all(x["integrity_score"] is None and x["p_value"] is None for x in empty)
    bands = {"ALERT": (0, 40), "WATCH": (40, 70), "NORMAL": (70, 100.01)}
    assert all(bands[x["state"]][0] <= x["integrity_score"] < bands[x["state"]][1] for x in items if x["state"] != "NO_DATA")


def test_errors_have_one_form(client):
    for route, q, status, code in (("/status", {"symbol": "DOGE"}, 400, "BAD_REQUEST"), ("/status", {"symbol": "BTCUSDT", "at": "2020-01-01T00:00:00Z"}, 404, "NOT_FOUND"), ("/nothing", {}, 404, "NOT_FOUND"),
                                   ("/windows", {"symbol": "BTCUSDT", "start": END, "end": START}, 400, "BAD_REQUEST"), ("/bars", {"symbol": "BTCUSDT", "start": "2022-01-01T00:00:00Z", "end": END}, 400, "BAD_REQUEST"),
                                   ("/impact", {"alert_id": "x"}, 404, "NOT_FOUND"), ("/replay/status", {"replay_id": "x"}, 404, "NOT_FOUND")):
        r = client.ask(route, **q)
        assert r.status_code == status and r.json()["error"]["code"] == code and r.json()["error"]["message"], route


def test_replay_reaches_the_websocket(client):
    with client.websocket_connect(config.load("api")["websocket_path"]) as ws:
        r = client.post(client.base + "/replay/start", json={"date": "2024-01-20", "symbol": "BTCUSDT", "speed": 6000}).json()
        got = [ws.receive_json() for _ in range(5)]
        assert r["state"] == "running" and got[0]["data"]["ts"] == "2024-01-20T00:00:00Z" and all(m["replay_id"] == r["replay_id"] for m in got)
        assert client.post(client.base + "/replay/stop", json={"replay_id": r["replay_id"]}).json()["state"] == "stopped"


def test_replay_keeps_its_speed_when_short_sleeps_do_not_wait(monkeypatch):
    """Windows ends a sleep below 16 ms at once."""
    import asyncio
    from c03.api import app
    sleep, hub, r = asyncio.sleep, app.Hub(), {"replay_id": "x", "state": "running"}
    monkeypatch.setattr(app.asyncio, "sleep", lambda s: sleep(0 if s < 0.016 else s))
    day = {"minutes": [{"ts": str(k)} for k in range(100)], "episodes": []}

    async def play():
        begin = asyncio.get_running_loop().time()
        await app.Replays(None, hub)._play(r, day, 0.01)
        return asyncio.get_running_loop().time() - begin
    assert 0.9 < asyncio.run(play()) < 3 and r["state"] == "finished"


# --------------------------------------------------------------- live
def test_live_minutes_equal_the_history(small, frozen):
    from c03.engine import live, registry
    from c03.features import normalise, trade_features
    from c03.scoring import integrity
    scorer, bars, cut, n = registry.current(), live.last_days("BTCUSDT", 28), 20 * 1440 + 700, 200
    coin = live.Coin("BTCUSDT", scorer, bars.iloc[:cut])
    rows = [coin.step(b)[0] for b in bars.iloc[cut:cut + n].to_dict("records")]
    z = normalise.normalise(trade_features.compute(bars.iloc[:cut + n]))[trade_features.feature_names()].to_numpy(np.float32)
    assert np.allclose(coin.z[-n:], z[-n:], atol=1e-5, equal_nan=True)
    fused = scorer.table(z)["fused"]
    assert np.allclose(coin.fused[-n:], fused[-n:], atol=1e-4, equal_nan=True)
    p = np.array([np.nan if r["p_value"] is None else r["p_value"] for r in rows])
    assert np.allclose(p, integrity.p_values(fused)[-n:], atol=0.002, equal_nan=True) and np.isfinite(p).sum() > n / 2


def made_up_stream():
    from conftest import DATE, make_trades
    from c03.data import barstore
    t = make_trades().sort_values(["time", "id"])
    t["id"], t["time"] = np.arange(1, len(t) + 1), t["time"] * 1000
    rows = list(zip(t.id, t.price, t.qty, t.time, t.is_buyer_maker))
    return rows, barstore.compute_bars(t, DATE, "BTCUSDT")[0], int(pd.Timestamp(DATE, tz="UTC").timestamp() // 60)


def test_live_bars_equal_the_bar_store_even_when_messages_were_lost():
    from c03.engine import live
    rows, day, first = made_up_stream()
    exchange = lambda symbol, a: [r for r in rows if r[0] >= a][:live.PAGE]
    m = live.Minutes("BTCUSDT", exchange)
    assert m.waiting
    for r in rows[1200:1500] + rows[2700:]:                                    # the start and a long hole are fetched again
        m.add(*r)
    assert not m.waiting and len(m.holes) == 2
    m.repair(first)
    for k in (0, 1, 3, 600, 1439):
        got, want = m.finish(first + k), day.iloc[k]
        assert got["has_trades"] == want["has_trades"] and not got["qc_flag"]
        for c in live.trade_features.COLUMNS[2:] if want["has_trades"] else []:
            assert got[c] == pytest.approx(want[c], rel=1e-9, nan_ok=True), c


def test_lost_trades_that_cannot_be_fetched_are_no_data():
    from c03.engine import live

    def fails(*_):
        raise OSError
    rows, _, first = made_up_stream()
    for fetch in (fails, lambda *_: []):
        m = live.Minutes("BTCUSDT", fetch)
        m.last = (rows[9][0], first)
        for r in rows[20:]:
            m.add(*r)
        m.repair(first)
        assert m.finish(first)["qc_flag"] and not m.finish(first + 1)["qc_flag"]


def test_live_service_stores_publishes_and_survives_a_gap(small, frozen, tmp_path):
    from c03.engine import live, registry
    from c03.store.repository import Repository, minute_number
    repo, sent = Repository(tmp_path / "live.sqlite"), []
    bars = lambda s: live.last_days(s, 28).iloc[:21 * 1440]
    service = live.Live(registry.current(), repo, sent.append, bars)
    last = service.coins["BTCUSDT"].minute
    assert service.finish("BTCUSDT", last) is None
    row = service.finish("BTCUSDT", last + 4, now=(last + 5) * 60 + 0.25)
    assert row["state"] == "NO_DATA" and row["integrity_score"] is None and row["delay_ms"] == 250 and sent[0]["type"] == "minute"
    assert repo.minute("BTCUSDT")["ts"] == last + 4 == minute_number(row["ts"] and pd.Timestamp(row["ts"] * 60, unit="s"))
    service.close_minutes("BTCUSDT", last + 9)
    coin = service.coins["BTCUSDT"]
    assert coin.minute == last + 4                                             # no trade seen yet: wait, do not guess
    states = iter(["NORMAL", "ALERT", "WATCH", "ALERT", *["NORMAL"] * 5, "NORMAL"])
    out = [coin._episode({"ts": 100 + k, "state": s, "integrity_score": 10.0, "evidence_level": "MODERATE"}) for k, s in enumerate(states)]
    assert out[0] is None and out[1]["end_ts"] is None and out[3]["alert_id"] == out[1]["alert_id"] and [o["end_ts"] for o in out if o and o["end_ts"]] == [103]
    repo.close()

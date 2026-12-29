"""HTTP and WebSocket layer of contract v1.1. `create_app` gets a Service; every rule about data lives there."""
import asyncio
import datetime as dt
import logging
import uuid
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import APIRouter, FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from c03.common import config
from c03.engine.service import NotFound, NotReady, episode_object, minute_object

log = logging.getLogger("c03.api")
Symbol = Literal["BTCUSDT", "ETHUSDT"]
LONGEST = 31 * 1440                      # minutes one request may ask for


class ReplayStart(BaseModel):
    date: dt.date
    symbol: Symbol
    speed: float = Field(60, gt=0, le=6000)


class ReplayStop(BaseModel):
    replay_id: str


class Confirmation(BaseModel):
    alert_id: str
    answer: Literal["manipulation", "normal", "unclear"]
    note: str = Field("", max_length=1000)


class Hub:
    """Sends every message to all open WebSockets. A slow reader loses its oldest messages, never the service its time."""

    def __init__(self, size=500):
        self.size, self.readers, self.loop = size, set(), None

    def publish(self, message):
        """May be called from any thread."""
        if self.loop and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self._spread, message)

    def _spread(self, message):
        for q in self.readers:
            if q.full():
                q.get_nowait()
            q.put_nowait(message)


def as_message(m):
    return {"type": m["type"], "data": minute_object(m["row"]) if m["type"] == "minute" else episode_object(m["row"])}


class Replays:
    """Plays a stored day again on the WebSocket, so other components can be built and shown without live data."""

    def __init__(self, service, hub):
        self.service, self.hub, self.running = service, hub, {}

    def start(self, date, symbol, speed):
        minutes = self.service.day(symbol, date)
        if not minutes["minutes"]:
            raise NotFound(f"no scored minutes of {symbol} on {date}")
        for r in self.running.values():                       # one replay at a time
            self._end(r, "stopped")
        key = uuid.uuid4().hex[:12]
        self.running = {key: {"replay_id": key, "state": "running", "current_ts": None}}
        self.running[key]["task"] = asyncio.get_running_loop().create_task(self._play(self.running[key], minutes, 60 / speed))
        return self.show(key)

    async def _play(self, r, day, wait):
        opens = {e["start"]: e for e in day["episodes"]}
        clock = asyncio.get_running_loop().time
        begin = clock()
        for k, m in enumerate(day["minutes"], 1):
            r["current_ts"] = m["ts"]
            self.hub._spread({"type": "minute", "data": m, "replay_id": r["replay_id"]})
            if m["ts"] in opens:
                self.hub._spread({"type": "episode", "data": opens[m["ts"]], "replay_id": r["replay_id"]})
            await asyncio.sleep(max(begin + k * wait - clock(), 0))           # by the clock: on Windows very short sleeps do not wait at all
        r["state"] = "finished"

    @staticmethod
    def _end(r, word):
        if r["state"] == "running":
            r["task"].cancel()
            r["state"] = word

    def stop(self, key):
        self.show(key)
        self._end(self.running[key], "stopped")
        return self.show(key)

    def show(self, key):
        if key not in self.running:
            raise NotFound(f"no replay {key}")
        return {k: self.running[key][k] for k in ("replay_id", "state", "current_ts")}


def moment(value):
    """A time of the contract: `2026-09-02T12:29:00Z`; without a zone it is UTC."""
    t = value if value.tzinfo else value.replace(tzinfo=dt.timezone.utc)
    return t.astimezone(dt.timezone.utc)


def period(start, end):
    a, b = moment(start), moment(end)
    if b <= a:
        raise ValueError("end must be after start")
    if (b - a).total_seconds() / 60 > LONGEST:
        raise ValueError("at most 31 days in one request")
    return a, b


def error(code, message, status):
    return JSONResponse({"error": {"code": code, "message": message}}, status)


def create_app(service, live=None):
    cfg, hub = config.load("api"), Hub()
    replays = Replays(service, hub)

    @asynccontextmanager
    async def lifespan(app):
        hub.loop, task = asyncio.get_running_loop(), None
        if live:
            live.publish = lambda m: hub.publish(as_message(m))
            service.live, task = live, asyncio.create_task(live.run())
        yield
        for r in replays.running.values():
            replays._end(r, "stopped")
        if task:
            task.cancel()

    app = FastAPI(title="C03 IntegritySense", version=cfg["contract_version"], lifespan=lifespan, docs_url=cfg["rest_prefix"] + "/docs", openapi_url=cfg["rest_prefix"] + "/openapi.json", redoc_url=None)
    api = APIRouter(prefix=cfg["rest_prefix"])

    app.add_exception_handler(RequestValidationError, lambda _, e: error("BAD_REQUEST", "; ".join(f"{'.'.join(map(str, x['loc'][1:]))}: {x['msg']}" for x in e.errors()), 400))
    app.add_exception_handler(ValueError, lambda _, e: error("BAD_REQUEST", str(e), 400))
    app.add_exception_handler(NotFound, lambda _, e: error("NOT_FOUND", str(e), 404))
    app.add_exception_handler(NotReady, lambda _, e: error("NOT_READY", str(e), 503))
    app.add_exception_handler(StarletteHTTPException, lambda _, e: error("NOT_FOUND" if e.status_code == 404 else "BAD_REQUEST", str(e.detail), e.status_code))
    app.add_exception_handler(Exception, lambda _, e: error("INTERNAL", "unexpected error, see the log of the service", 500))

    @api.get("/health")
    def health():
        return service.health()

    @api.get("/status")
    def status(symbol: Symbol, at: dt.datetime | None = None):
        return service.status(symbol, moment(at) if at else None)

    @api.get("/bars")
    def bars(symbol: Symbol, start: dt.datetime, end: dt.datetime):
        return service.bars(symbol, *period(start, end))

    @api.get("/windows")
    def windows(symbol: Symbol, start: dt.datetime, end: dt.datetime):
        return service.windows(symbol, *period(start, end))

    @api.get("/alerts")
    def alerts(start: dt.datetime, end: dt.datetime, symbol: Symbol | None = None):
        a, b = moment(start), moment(end)
        if b <= a:
            raise ValueError("end must be after start")
        return service.alerts(symbol, a, b)

    @api.get("/day")
    def day(symbol: Symbol, date: dt.date):
        return service.day(symbol, date)

    @api.get("/reliability")
    def reliability(symbol: Symbol, at: dt.datetime):
        return service.reliability(symbol, moment(at))

    @api.get("/explain")
    def explain(symbol: Symbol, at: dt.datetime):
        return service.explain(symbol, moment(at))

    @api.get("/pattern")
    def pattern(alert_id: str):
        return service.pattern(alert_id)

    @api.get("/similar")
    def similar(symbol: Symbol, at: dt.datetime, k: int = Query(5, ge=1, le=20)):
        return service.similar(symbol, moment(at), k)

    @api.get("/model-info")
    def model_info():
        return service.model_info()

    @api.get("/impact")
    def impact(alert_id: str):
        return service.impact(alert_id)

    @api.get("/impact/summary")
    def impact_summary(symbol: Symbol):
        return service.impact_summary(symbol)

    @api.post("/confirm")
    def confirm(body: Confirmation):
        return service.confirm(body.alert_id, body.answer, body.note)

    @api.post("/replay/start")
    async def replay_start(body: ReplayStart):
        return replays.start(body.date, body.symbol, body.speed)

    @api.post("/replay/stop")
    async def replay_stop(body: ReplayStop):
        return replays.stop(body.replay_id)

    @api.get("/replay/status")
    async def replay_status(replay_id: str):
        return replays.show(replay_id)

    app.include_router(api)

    @app.websocket(cfg["websocket_path"])
    async def stream(ws: WebSocket):
        await ws.accept()
        queue = asyncio.Queue(hub.size)
        hub.readers.add(queue)

        async def send():
            while True:
                await ws.send_json(await queue.get())

        sender = asyncio.create_task(send())
        try:
            while True:
                await ws.receive_text()                       # nothing is expected; this notices when the reader leaves
        except WebSocketDisconnect:
            pass
        finally:
            hub.readers.discard(queue)
            sender.cancel()

    return app


def serve(host, port, with_live):
    import uvicorn

    from c03.common import logging as c03_logging
    from c03.engine.service import Service
    from c03.store.repository import Repository
    c03_logging.setup()
    repo = Repository()
    service, live = Service(repo), None
    if with_live:
        from c03.engine.live import Live
        live = Live(service.scorer, repo)
    uvicorn.run(create_app(service, live), host=host, port=port, log_level="info")
    return 0

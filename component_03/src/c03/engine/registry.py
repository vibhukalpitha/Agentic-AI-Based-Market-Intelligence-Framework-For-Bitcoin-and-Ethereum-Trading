"""Released model versions: which one is live, which ones came before, and back again if a new one is worse."""
import datetime as dt
import os

from c03.engine import bundle
from c03.engine.scorer import Scorer
from c03.models.base import read_json, write_json


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def state():
    f = bundle.root() / "current.json"
    return read_json(bundle.root(), "current.json") if f.exists() else {"version": None, "history": []}


def versions():
    """All complete versions, oldest first."""
    found = [read_json(f.parent, f.name) for f in bundle.root().glob("*/manifest.json") if not f.parent.name.endswith(".part")]
    return sorted(found, key=lambda m: (m["trained_until"], m["created"]))


def activate(version, why):
    if not (bundle.root() / version / "manifest.json").exists():
        raise ValueError(f"there is no model version {version}")
    s = state()
    s = {"version": version, "history": [*s["history"], {"version": version, "since": _now(), "why": why}]}
    write_json(bundle.root(), "current.json.new", s)
    os.replace(bundle.root() / "current.json.new", bundle.root() / "current.json")               # a crash never leaves half a file
    return version


def rollback(why="rollback"):
    """Back to the version that was live before the present one."""
    s = state()
    earlier = [h["version"] for h in s["history"] if h["version"] != s["version"]]
    if not earlier:
        raise ValueError("there is no earlier model version")
    return activate(earlier[-1], why)


def current():
    """The live model version, loaded. The first time the frozen score is released."""
    if state()["version"] is None:
        found = versions()
        activate(found[-1]["version"] if found else bundle.write_first().name, "first release")
    return Scorer(bundle.root() / state()["version"])

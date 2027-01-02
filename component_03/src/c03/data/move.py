"""Take the scoring work to another machine and back. Commands: python -m c03 move <pack | unpack | results | merge> --file FILE [--test | --orderbook | --real-btc]

  pack     what `models relations`, `models scan`, `models refresh`, `score dev` and `score refresh` need, in one file
  unpack   put it into an empty data folder
  results  everything that is new since `unpack`, in one file
  merge    put the results into the first data folder
Without --test no minute and no event of the TEST period is packed. `pack --test` adds them for protocol T1; it is refused until the score is final.
`pack --orderbook` packs only the order-book detector and its TRAIN and TUNE days (protocol L2, section 8); no second of its TEST days leaves Drive.
`pack --real-btc` packs only what `realbtc train` needs (protocol B1): planted days and minutes up to the end of DEV, the early pumps, the released version. The cases are measured on Drive.
No pump of the V2 hold-out is ever packed. Paths inside the file are relative to the data folder.
"""
import argparse
import datetime as dt
import json
import os
import tarfile
import tempfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from c03.common import config, paths

LISTING = ".unpacked.json"                     # what was there after `unpack`
RESULT_PLACES = ("models/", "scores/", "score_s4.zip", "features/test_opened/")
SKIP = ("out_of_fold.parquet",)


def _date_of(file):
    """Day in the name SYMBOL_DATE.parquet, None for other names."""
    part = file.stem.split("_")[-1]
    return part if len(part) == 10 and part[4] == part[7] == "-" else None


def needed():
    """Files to pack besides the feature history, relative to the data folder."""
    from c03.models import train
    root, last = paths.data_dir(), config.load("splits")["splits"]["DEV"]["end"]
    places = [root / "features" / "injected", *(paths.injected_dir(x) / v / "events" for x in (False, True) for v in ("A", "B"))]
    files = [f for p in places for f in sorted(p.rglob("*.parquet")) if (_date_of(f) or "9999") <= last]
    files += [f for period in ("calibration", "realism") for f in train.pump_files(period)]          # never the pumps of 2020 and later
    models = paths.models_dir()
    kept = [train.round_folder().name, "m2", "m3", "m4", "m5", *(p.name for p in sorted(models.glob("s4_round*")))]
    files += [f for name in kept for f in sorted((models / name).rglob("*")) if f.is_file() and f.name not in SKIP and f.suffix != ".part"]
    return [f.relative_to(root) for f in files]


def needed_for_test():
    """Planted TEST days as bars, and the real bars their features are computed with."""
    from c03.data import barstore
    from c03.features.build import CONTEXT_DAYS
    from c03.scoring import integrity, opened
    if not integrity.active().get("adopted"):
        raise ValueError("the refreshed score is not adopted: there is nothing to do for TEST on another machine")
    root, files = paths.data_dir(), []
    for name, (kind, version) in opened.SETS.items():
        for f in opened.event_files(name):
            symbol, date = f.stem.split("_")
            files += [f, paths.injected_dir(kind) / version / "bars_1m" / symbol / date[:4] / f.name]
            before = pd.date_range(end=pd.Timestamp(date) - pd.Timedelta(days=1), periods=CONTEXT_DAYS).strftime("%Y-%m-%d")
            files += [Path(barstore.paths(str(root / "barstore_v2"), symbol, d)[0]) for d in before]
    files += sorted((root / "scores").glob(f"*_{config.load('splits')['splits']['CAL']['end']}.parquet"))          # untouched DEV minutes for the placebo
    return sorted({f.relative_to(root) for f in files})


def needed_for_orderbook():
    """The TRAIN and TUNE days and the models of the order-book detector; never a day or a score of its TEST."""
    from c03.orderbook import build, detector
    root, last, files = paths.data_dir(), config.load("orderbook")["splits"]["TUNE"]["end"], []
    for symbol in config.load("data")["symbols"]:
        for days in build.plan():
            f = next((f for f in (build.file_of(symbol, d) for d in days) if build.facts(f)), None)
            if f and _date_of(f) <= last:
                files.append(f)
    if not files:
        raise FileNotFoundError(f"no order-book days in {root / 'orderbook'}")
    first = detector.place(of_round=True).name
    files += [f for p in sorted(paths.models_dir().glob(f"{first}*")) for f in sorted(p.rglob("*")) if f.is_file() and f.suffix != ".part" and "scores_test" not in f.parts]
    return [f.relative_to(root) for f in files]


def pack_orderbook(file):
    root, files = paths.data_dir(), needed_for_orderbook()
    size = _write(file, [(root / f, f.as_posix()) for f in files])
    print(f"packed {len(files)} files, {size / 1e9:.2f} GB, order-book days up to {config.load('orderbook')['splits']['TUNE']['end']}")


def needed_for_real_btc():
    """Only what the training of protocol B1 reads, besides the feature history."""
    from c03.engine import bundle, registry
    from c03.models import train
    from c03.scoring import integrity
    root, last, live = paths.data_dir(), config.load("splits")["splits"]["DEV"]["end"], registry.state()["version"]
    if live is None:
        raise ValueError("no model version is released: the design of the score comes from it")
    places = [root / "features" / "injected", *(paths.injected_dir(x) / v / "events" for x in (False, True) for v in ("A", "B"))]
    files = [f for p in places for f in sorted(p.rglob("*.parquet")) if (_date_of(f) or "9999") <= last]
    files += train.pump_files("calibration")
    files += [train.round_folder() / "result_M1.json", *(f for f in (integrity.folder() / "frozen.json", integrity.folder() / "refresh.json") if f.exists())]
    files += [bundle.root() / "current.json", *(f for f in sorted((bundle.root() / live).rglob("*")) if f.is_file())]
    return [f.relative_to(root) for f in files]


def _write(file, members):
    """tar of (path on disk, name inside); finished files only get the real name."""
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    part = file.with_name(file.name + ".part")
    with tarfile.open(part, "w") as t:                                   # parquet and weights are compressed already
        for path, name in members:
            t.add(path, name)
    os.replace(part, file)
    return file.stat().st_size


def pack(file, test=False, real_btc=False):
    last = config.load("splits")["splits"]["TEST" if test else "DEV" if real_btc else "CAL"]["end"]
    root, end = paths.data_dir(), pd.Timestamp(last, tz="UTC") + pd.Timedelta(days=1)
    files = needed_for_real_btc() if real_btc else needed() + (needed_for_test() if test else [])
    with tempfile.TemporaryDirectory() as tmp:
        history = []
        for symbol in config.load("data")["symbols"]:
            name = f"features/{symbol}.parquet"
            pq.write_table(pq.read_table(root / name, filters=[("ts_utc", "<", end)]), Path(tmp) / f"{symbol}.parquet", compression="zstd")
            history.append((Path(tmp) / f"{symbol}.parquet", name))
        size = _write(file, [*history, *((root / f, f.as_posix()) for f in files)])
    print(f"packed {len(files) + len(history)} files, {size / 1e9:.2f} GB, days up to {last}")


def _extract(file, root):
    """The `data` filter refuses paths outside the folder. A manifest says that a model is complete, so these files come last."""
    with tarfile.open(file) as t:
        members = [m for m in t.getmembers() if m.isfile()]
        for m in sorted(members, key=lambda m: m.name.endswith(".json")):
            t.extract(m, root, filter="data")
    return [m.name for m in members]


def _state(root):
    return {f.relative_to(root).as_posix(): [f.stat().st_size, f.stat().st_mtime_ns] for f in sorted(root.rglob("*")) if f.is_file()}


def unpack(file):
    root = paths.data_dir()
    if (root / LISTING).exists():
        print("already unpacked")
        return
    if root.exists() and any(root.iterdir()):
        raise paths.SettingError(f"{root} is not empty")
    root.mkdir(parents=True, exist_ok=True)
    names = _extract(file, root)
    (root / LISTING).write_text(json.dumps(_state(root)))
    print(f"unpacked {len(names)} files into {root}")


def results(file):
    root = paths.data_dir()
    before = json.loads((root / LISTING).read_text())
    new = [n for n, s in _state(root).items() if before.get(n) != s and n.startswith(RESULT_PLACES) and not n.endswith(".part") and not (n.startswith("models/orderbook") and "/scores_" in n)]            # these scores are large and quick to make again
    size = _write(file, [(root / n, n) for n in new])
    print(f"{len(new)} new files, {size / 1e6:.0f} MB")


def merge(file):
    root, note = paths.data_dir(), paths.models_dir() / "moved_in.json"
    with tarfile.open(file) as t:
        wrong = [m.name for m in t.getmembers() if not m.name.startswith(RESULT_PLACES)]
    if wrong:
        raise ValueError(f"not a results file: {wrong[:3]}")
    names = _extract(file, root)
    note.parent.mkdir(parents=True, exist_ok=True)
    log = json.loads(note.read_text()) if note.exists() else []
    note.write_text(json.dumps([*log, {"when": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "files": len(names)}], indent=1))
    print(f"{len(names)} files are in {root}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="c03 move", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["pack", "unpack", "results", "merge"])
    ap.add_argument("--file", required=True)
    ap.add_argument("--test", action="store_true", help="pack: also what protocol T1 needs to open TEST")
    ap.add_argument("--orderbook", action="store_true", help="pack: only the order-book detector with its TRAIN and TUNE days")
    ap.add_argument("--real-btc", action="store_true", help="pack: only the training of protocol B1")
    a = ap.parse_args(argv)
    {"pack": lambda f: pack_orderbook(f) if a.orderbook else pack(f, a.test, a.real_btc), "unpack": unpack, "results": results, "merge": merge}[a.cmd](a.file)
    return 0

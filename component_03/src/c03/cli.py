"""Command line entry point: python -m c03 <command>."""
import argparse
import subprocess
import sys

from c03 import __version__
from c03.common import config, paths
from c03.common.hashing import sha256_config


def cmd_info(_):
    print(f"c03 {__version__}  python {sys.version.split()[0]}")
    print(f"configs: {paths.config_dir()}")
    for name, cfg in config.load_all().items():
        print(f"  {name:<9} {cfg['status']:<9} sha256 {sha256_config(cfg)[:12]}")
    print(f"data:    {paths.data_dir()}")
    print(f"models:  {paths.models_dir()}")
    return 0


def cmd_test(a):
    return subprocess.call([sys.executable, "-m", "pytest", *a.pytest_args], cwd=paths.COMPONENT_ROOT)


def cmd_pack_1m(a):
    from c03.data.pack import pack_1m
    n, size = pack_1m(a.store or paths.data_dir() / "barstore_v2", a.out or paths.data_dir() / "bars_1m.zip")
    print(f"packed {n} files, {size / 1e9:.2f} GB")
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    paths.load_env_file()
    try:
        if argv[:1] == ["barstore"]:
            from c03.data import barstore
            return barstore.main(argv[1:])
        if argv[:1] == ["synth"]:
            from c03.synth import build
            return build.main(argv[1:])
        if argv[:1] == ["features"]:
            from c03.features import build
            return build.main(argv[1:])
        if argv[:1] == ["models"]:
            from c03.models import train
            return train.main(argv[1:])
        if argv[:1] == ["score"]:
            from c03.scoring import run
            return run.main(argv[1:])
        if argv[:1] == ["move"]:
            from c03.data import move
            return move.main(argv[1:])
        if argv[:1] == ["orderbook"]:
            from c03.orderbook import build
            return build.main(argv[1:])
        ap = argparse.ArgumentParser(prog="c03", description="C03 IntegritySense")
        sub = ap.add_subparsers(dest="cmd", required=True)
        sub.add_parser("info", help="show configs and folders").set_defaults(fn=cmd_info)
        sub.add_parser("test", help="run the tests; extra options go to pytest").set_defaults(fn=cmd_test)
        sub.add_parser("barstore", help="build and verify the Bar Store: day, run, check, verify")
        sub.add_parser("synth", help="synthetic events: plan, days, pumps, realism, pack")
        sub.add_parser("features", help="normalised features: history, injected")
        sub.add_parser("models", help="train and compare the detectors (protocol M1): train, pumps, report, oof, pack")
        sub.add_parser("score", help="fused score and Integrity Score (protocol S4): dev, test, report, pack")
        sub.add_parser("move", help="take the scoring work to another machine and back: pack, unpack, results, merge")
        sub.add_parser("orderbook", help="rebuilt order books, one row per second (protocol L2): plan, days, verify, train, tune, test, pack")
        p = sub.add_parser("pack-1m", help="zip bars_1m for the one laptop download")
        p.add_argument("--store")
        p.add_argument("--out")
        p.set_defaults(fn=cmd_pack_1m)
        a, extra = ap.parse_known_args(argv)
        if extra and a.cmd != "test":
            ap.error(f"unknown arguments: {' '.join(extra)}")
        a.pytest_args = extra
        return a.fn(a)
    except (paths.SettingError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

"""`orderbook arms`: train the arms of protocol L2, section 8, compare them on TUNE and keep one. TEST stays closed."""
import contextlib
import logging
import os

from c03.common import config, paths
from c03.models import torch_tools
from c03.models.base import read_json, write_json
from c03.orderbook import check, detector, result

log = logging.getLogger("c03.orderbook")
NAME = "C03_CFG__ORDERBOOK_DETECTOR__ARM"


@contextlib.contextmanager
def use(arm):
    """Everything inside works with this arm."""
    before = os.environ.get(NAME)
    os.environ[NAME] = arm
    try:
        yield
    finally:
        os.environ.pop(NAME) if before is None else os.environ.update({NAME: before})


def cmd_arms(a):
    choice = paths.models_dir() / detector.CHOICE
    if choice.exists():
        print(markdown(read_json(paths.models_dir(), detector.CHOICE)))
        return 0
    c = config.load("orderbook_detector")
    for folder in (detector.place(of_round=True), *(paths.models_dir() / f"{detector.place(of_round=True).name}_{n}" for n in c["arms"])):
        if (folder / "result_test.json").exists():
            raise ValueError("TEST was already opened: the detector cannot be changed any more")
    if not (detector.place(of_round=True) / "frozen.json").exists():
        raise ValueError("round 2 is not frozen yet: run `orderbook tune` first")
    lost = [m[0] for m in detector.plan() if m[0] != "transformer" and not detector.ready(detector.folder(*m))]
    if lost:
        raise ValueError(f"{len(lost)} models of round 2 are missing or belong to other settings: nothing is trained, so that nothing is replaced by mistake")
    if torch_tools.device() == "cpu" and not a.cpu:
        raise ValueError("the arms are made for a GPU; without one this takes days (--cpu starts it anyway)")
    data, rows = None, {}
    for name in c["arms"]:
        with use(name):
            log.info("arm %s", name)
            data = detector.train_missing(data)
    for name in c["arms"]:
        with use(name):
            result.cmd_tune(None)
            frozen = read_json(result.folder(), "frozen.json")
            rows[name] = {"candidate": frozen["chosen"], **frozen["candidates"][frozen["chosen"]], "left_out_by_pattern": frozen["tune"]["unseen"]["by_pattern"], "version_b": frozen["tune"]["H-O3"]["detectors"]["chosen"]["B"]}
    best = max(rows, key=lambda n: rows[n]["mean"])
    out = {"arms": rows, "best": best, "arm": best if best != "base" and rows[best]["mean"] >= rows["base"]["mean"] + c["arm_rule"]["min_gain"] else None}
    if out["arm"]:
        with use(best):
            check.cmd_check(None)
            out["placebo"] = read_json(result.folder(), "frozen.json")["check"]["placebo"]["pass"]
        if not out["placebo"]:
            out["arm"] = None                                                  # round 2 passed the same check
    write_json(paths.models_dir(), detector.CHOICE, out)
    print(markdown(out))
    return 0


def markdown(r):
    lines = ["# L2 improvement round (protocol L2, section 8; TUNE, 2 false episodes per coin-day)", "", "| Arm | Candidate | Shown | Left out | Mean | Left out by pattern | Version B |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {n}{' (best)' if n == r['best'] else ''} | {v['candidate']} | {v['seen']:.3f} | {v['unseen']:.3f} | {v['mean']:.3f} | {', '.join(f'{p} {x:.3f}' for p, x in v['left_out_by_pattern'].items())} | {v['version_b']:.3f} |" for n, v in r["arms"].items()]
    if "placebo" in r:
        lines += ["", f"Placebo check of the best arm: {'passed' if r['placebo'] else 'FAILED'}"]
    return "\n".join([*lines, "", f"Kept: {'arm ' + r['arm'] if r['arm'] else 'round 2, as it was frozen'}. TEST: still closed."])

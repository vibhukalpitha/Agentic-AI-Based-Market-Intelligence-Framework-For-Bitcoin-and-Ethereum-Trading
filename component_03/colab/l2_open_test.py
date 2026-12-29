# C03 order-book detector: opens TEST once with the frozen detector (protocol L2). Only after the checks of section 5 passed. About 2 to 3 hours without a GPU.
# After a disconnect run the cell again: finished days are kept.
import os
import subprocess
import sys

from google.colab import drive

REPO = "https://github.com/vibhukalpitha/Agentic-AI-Based-Market-Intelligence-Framework-For-Bitcoin-and-Ethereum-Trading"
BRANCH = "Component03-new"
CODE = "/content/c03_code"
APP = CODE + "/component_03"

drive.mount("/content/drive")
os.environ.update(C03_RUNTIME="colab", C03_DATA_DIR="/content/drive/MyDrive/integritysense_data", PYTHONUNBUFFERED="1")


def sh(*cmd, cwd=None):
    """Run one command and show its output live."""
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for line in p.stdout:
            print(line, end="")
        return p.wait()
    finally:
        p.terminate()


def c03(*args):
    return sh(sys.executable, "-m", "c03", *args, cwd=APP)


def must(code, what):
    if code != 0:
        raise SystemExit(f"STOPPED: {what} failed. Copy the lines above to Claude.")


if not os.path.isdir(CODE):
    must(sh("git", "clone", "-q", "--depth", "1", "-b", BRANCH, REPO, CODE), "clone")
must(sh("git", "pull", "-q", "--ff-only", cwd=CODE), "pull")
sh("git", "log", "-1", "--format=code version: %h %s", cwd=CODE)
must(sh(sys.executable, "-m", "pip", "install", "-q", "-e", APP + "[models,orderbook]"), "install")

# TEST can be opened only once, so first: is it really the detector that was kept, and are all days there?
CHECK = """
from c03.models.base import read_json
from c03.orderbook import build, detector, result
frozen, days = read_json(result.folder(), "frozen.json"), len(build.good_days("TEST"))
placebo = frozen.get("check", {}).get("placebo", {}).get("pass")
print(f"detector: arm {detector.arm()}, {frozen['chosen']}, folder {result.folder().name}, placebo passed: {placebo}, settings fit: {frozen['settings'] == result.settings()}, TEST coin-days: {days}")
for part in (None, *detector.PATTERNS):
    detector.Models(part)
raise SystemExit(0 if detector.arm() == "mixed" and placebo and frozen["settings"] == result.settings() and days == 48 else 1)
"""
must(sh(sys.executable, "-c", CHECK, cwd=APP), "the check before TEST (TEST was NOT opened)")
must(c03("orderbook", "test"), "TEST (run the cell again)")
must(c03("orderbook", "pack"), "pack")
print("ALL DONE: TEST was opened. Copy everything above to Claude.")

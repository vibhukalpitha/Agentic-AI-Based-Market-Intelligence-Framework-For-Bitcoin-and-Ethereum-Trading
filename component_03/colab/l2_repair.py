# C03 order-book detector (protocol L2, section 6): first why the placebo check failed, then the repaired detector on TRAIN and TUNE and the same check again. TEST stays closed.
# Works without a GPU (about 8 hours, from the last training). After a disconnect run the cell again: finished models and days are kept.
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

os.environ["C03_CFG__ORDERBOOK_DETECTOR__REPAIR"] = "null"                       # the detector that failed
must(c03("orderbook", "diagnose"), "diagnosis (run the cell again)")
del os.environ["C03_CFG__ORDERBOOK_DETECTOR__REPAIR"]
must(c03("orderbook", "train"), "training (run the cell again)")
must(c03("orderbook", "tune"), "comparison on TUNE (run the cell again)")
must(c03("orderbook", "check"), "check (run the cell again)")
must(c03("orderbook", "pack"), "pack")
print("ALL DONE: the repaired detector is checked, TEST is still closed. Copy everything above to Claude.")

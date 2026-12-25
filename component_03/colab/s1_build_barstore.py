# C03 S1: download raw trades and build the Bar Store. Safe to run again: finished days are skipped.
import os
import subprocess
import sys

from google.colab import drive

REPO = "https://github.com/vibhukalpitha/Agentic-AI-Based-Market-Intelligence-Framework-For-Bitcoin-and-Ethereum-Trading"
BRANCH = "Component03-new"
CODE = "/content/c03_code"
APP = CODE + "/component_03"
START, END = "2021-11-01", "2026-12-24"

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
must(sh(sys.executable, "-m", "pip", "install", "-q", "-e", APP), "install")

must(c03("barstore", "check"), "Binance check")

for symbol in ("BTCUSDT", "ETHUSDT"):
    c03("barstore", "run", "--symbols", symbol, "--start", START, "--end", END, "--raw-dir", "/content")
must(c03("barstore", "verify", "--symbols", "BTCUSDT", "ETHUSDT", "--start", START, "--end", END), "verify")
must(c03("pack-1m"), "pack")
print("ALL DONE: bars_1m.zip is in Drive, integritysense_data folder")

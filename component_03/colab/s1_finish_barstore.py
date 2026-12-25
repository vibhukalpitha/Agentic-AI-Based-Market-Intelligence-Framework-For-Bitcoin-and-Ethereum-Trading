# C03 S1: repair two ETH days, compare every day with the klines again, make bars_1m.zip.
# Safe to run again. Takes the code from GitHub, so push the update first.
import os
import subprocess
import sys

from google.colab import drive

REPO = "https://github.com/vibhukalpitha/Agentic-AI-Based-Market-Intelligence-Framework-For-Bitcoin-and-Ethereum-Trading"
BRANCH = "Component03-new"
CODE = "/content/c03_code"
APP = CODE + "/component_03"
START, END = "2021-11-01", "2026-12-24"
REPAIR = [("ETHUSDT", "2026-04-29"), ("ETHUSDT", "2026-07-24")]      # Binance files with repeated rows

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
if "def cmd_recheck" not in open(APP + "/src/c03/data/barstore.py", encoding="utf-8").read():
    raise SystemExit("STOPPED: the update is not on GitHub yet. Push it, then run this cell again.")
must(sh(sys.executable, "-m", "pip", "install", "-q", "-e", APP), "install")

for symbol, day in REPAIR:
    must(c03("barstore", "day", "--symbol", symbol, "--date", day, "--raw-dir", "/content"), f"repair {symbol} {day}")
must(c03("barstore", "recheck", "--raw-dir", "/content"), "recheck")
clean = c03("barstore", "verify", "--symbols", "BTCUSDT", "ETHUSDT", "--start", START, "--end", END) == 0
must(c03("pack-1m"), "pack")
print("ALL DONE: bars_1m.zip is in Drive, integritysense_data folder" if clean else
      "ZIP MADE, but verify found problems: copy the PROBLEM lines above to Claude")

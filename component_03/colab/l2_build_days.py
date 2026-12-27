# C03 order books (protocol L2): 90 days of BTC and ETH, rebuilt from updates and kept as one row per second. No GPU needed.
# 30 to 50 GB pass through Colab and are not stored; about 2 to 3 GB of results go to Drive. After a disconnect run the cell again: finished days are kept.
import os
import shutil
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
must(sh(sys.executable, "-m", "pip", "install", "-q", "-e", APP + "[orderbook]"), "install")

free = shutil.disk_usage("/content/drive/MyDrive").free / 1e9
print(f"free on Drive: {free:.1f} GB")
if free < 4:
    raise SystemExit("STOPPED: less than 4 GB free on Drive. Copy this to Claude.")
must(c03("orderbook", "days"), "order book days (run the cell again)")
print("ALL DONE: the order book days are in Drive. Copy everything above to Claude.")

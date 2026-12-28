# C03 impact and recovery (protocol R1): how strongly does the market move around an alert, and how long until it is back to usual? CPU.
# dev fixes the baseline length, test measures the alerts of TEST once; then all pictures are drawn. Finished parts are not computed again.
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
must(sh(sys.executable, "-m", "pip", "install", "-q", "-e", APP + "[models,orderbook,figures]"), "install")

if not os.path.exists(os.environ["C03_DATA_DIR"] + "/models/impact/result_dev.json"):
    must(c03("impact", "dev"), "impact on DEV")
must(c03("impact", "test"), "impact on TEST")
result = c03("figures")
from pathlib import Path

from IPython.display import Image, display

for f in sorted(Path(os.environ["C03_DATA_DIR"], "figures").glob("impact_*.png")):
    print(f.name)
    display(Image(str(f), width=900))
must(result, "drawing")
print("ALL DONE: impact and recovery are measured; copy everything above to Claude. The pictures are in Drive, folder integritysense_data/figures.")

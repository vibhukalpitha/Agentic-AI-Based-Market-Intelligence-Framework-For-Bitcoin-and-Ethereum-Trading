# C03 version 2, the one test on December 2026 (protocol N2, section 4): downloads December, plants the patterns, scores once. CPU. A stopped run goes on.
# It refuses to open December while configs/version2_choice.yaml is not frozen. The real pumps stay closed.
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
must(sh(sys.executable, "-m", "pip", "install", "-q", "-e", APP + "[models]"), "install")

must(c03("barstore", "run", "--start", "2026-12-01", "--end", "2026-12-31", "--raw-dir", "/content"), "December in the Bar Store (run the cell again)")
must(c03("barstore", "verify", "--symbols", "BTCUSDT", "ETHUSDT", "--start", "2026-12-01", "--end", "2026-12-31"), "check of December")
must(c03("synth", "days", "--december", "--raw-dir", "/content"), "planted days of December (run the cell again)")
must(c03("version2", "december-ready"), "last check before the opening")
must(c03("version2", "december"), "December test (run the cell again, it goes on)")
print("ALL DONE: December 2026 is opened once and measured. The real pumps are still closed. Copy everything above to Claude.")

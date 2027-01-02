# C03 on real BTC (protocol B1): trains the score again without the future (GPU), then measures four documented false news and 47 official news moments, once.
# The released system and the test on real pumps are not touched. Every finished model is kept on Drive: after a stop run the cell again.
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


must(sh("nvidia-smi", "-L") if shutil.which("nvidia-smi") else 1, "GPU check (Runtime > Change runtime type > T4 GPU)")
if not os.path.isdir(CODE):
    must(sh("git", "clone", "-q", "--depth", "1", "-b", BRANCH, REPO, CODE), "clone")
must(sh("git", "pull", "-q", "--ff-only", cwd=CODE), "pull")
sh("git", "log", "-1", "--format=code version: %h %s", cwd=CODE)
must(sh(sys.executable, "-m", "pip", "install", "-q", "-e", APP + "[models]"), "install")

must(c03("realbtc", "train"), "training (run the cell again, it goes on)")
must(c03("realbtc", "measure"), "measuring (run the cell again)")
print("ALL DONE: the false news cases on BTC are measured once. Copy everything above to Claude.")

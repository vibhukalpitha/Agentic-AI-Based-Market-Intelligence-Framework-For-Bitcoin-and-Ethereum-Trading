# C03 S4, protocols M3, M4 and M5: train the co-movement score and the temporal graph network (with and without edges), refresh all models
# month by month, and choose the fused score with and without the refresh and the scan (scoring round 3). Needs the finished s4_fuse_scores cell. Needs a GPU runtime: without one the graph
# network would score for most of a day.
# The TEST period stays closed. After a disconnect run the cell again: it goes on where it stopped.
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

must(c03("models", "relations"), "training (run the cell again)")
must(c03("models", "scan"), "scan (run the cell again)")
must(c03("score", "dev"), "fused score (run the cell again)")
must(c03("models", "refresh"), "monthly refresh (run the cell again)")
must(c03("score", "refresh"), "refreshed score (run the cell again)")
must(c03("score", "pack"), "pack")
print("ALL DONE: the fused score is frozen, TEST is still closed. Copy everything from '# S4 Integrity Score' to here and send it to Claude.")

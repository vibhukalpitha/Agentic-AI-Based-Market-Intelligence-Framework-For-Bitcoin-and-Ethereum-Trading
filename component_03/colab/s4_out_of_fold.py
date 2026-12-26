# C03 S4, step 1 (GPU runtime): scores of the three detectors on days they never saw, the input of the fused score.
# 45 models (5 time blocks, 3 detectors, 3 seeds). Each is saved at once: after a disconnect run the cell again.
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

must(c03("models", "oof"), "out-of-fold scores (run the cell again)")
must(c03("models", "pack"), "pack")
print("ALL DONE: out-of-fold scores are in Drive and in models_m1.zip. Tell Claude that this cell finished.")

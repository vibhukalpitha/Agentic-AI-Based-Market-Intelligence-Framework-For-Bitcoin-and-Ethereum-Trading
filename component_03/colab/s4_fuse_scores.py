# C03 S4, protocol M2: train the detectors for unseen kinds of manipulation, then choose the fused score again.
# Training needs a GPU runtime. When it is finished, the rest also runs without a GPU (a few hours instead of minutes).
# Needs the finished s3_train_models cell. The TEST period stays closed. After a disconnect run the cell again: it goes on where it stopped.
import glob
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


gpu = bool(shutil.which("nvidia-smi")) and sh("nvidia-smi", "-L") == 0
trained = len(glob.glob(os.environ["C03_DATA_DIR"] + "/models/m2/*/*/manifest.json"))
print("GPU:", "yes" if gpu else "no", "| trained detectors:", trained, "of 12")
if not gpu:
    must(0 if trained == 12 else 1, "GPU check: training is not finished yet (Runtime > Change runtime type > T4 GPU)")
    os.environ["OMP_NUM_THREADS"] = str(os.cpu_count())
if not os.path.isdir(CODE):
    must(sh("git", "clone", "-q", "--depth", "1", "-b", BRANCH, REPO, CODE), "clone")
must(sh("git", "pull", "-q", "--ff-only", cwd=CODE), "pull")
sh("git", "log", "-1", "--format=code version: %h %s", cwd=CODE)
must(sh(sys.executable, "-m", "pip", "install", "-q", "-e", APP + "[models]"), "install")

must(c03("models", "unseen"), "training (run the cell again)")
must(c03("score", "dev"), "fused score (run the cell again)")
must(c03("score", "pack"), "pack")
print("ALL DONE: the fused score is frozen, TEST is still closed. Copy everything from '# S4 Integrity Score' to here and send it to Claude.")

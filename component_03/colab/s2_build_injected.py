# C03 S2: add synthetic events to 140 chosen days, build real pump events, run protocol S-R1, make injected.zip.
# Safe to run again: days already built with the present settings are skipped. Needs the finished Bar Store in Drive.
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
must(sh(sys.executable, "-m", "pip", "install", "-q", "-e", APP), "install")

must(c03("synth", "plan"), "plan (is the S2 update pushed?)")
must(c03("synth", "calibrate", "--raw-dir", "/content"), "pump templates (is the repair pushed?)")
must(c03("synth", "days", "--raw-dir", "/content"), "injected days (run the cell again)")
must(c03("synth", "pumps", "--raw-dir", "/content"), "pump events (run the cell again)")
must(c03("synth", "controls", "--raw-dir", "/content"), "same-coin controls (run the cell again)")
must(c03("synth", "realism"), "realism check")
must(c03("synth", "pack"), "pack")
print("ALL DONE: injected.zip is in Drive, integritysense_data folder. Copy the S-R1 numbers above to Claude.")

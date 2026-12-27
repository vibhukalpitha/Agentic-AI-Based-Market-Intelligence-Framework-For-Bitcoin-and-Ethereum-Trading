# C03: the bridge between Drive and Kaggle (CPU runtime, nothing goes through the laptop). Run it before and after the Kaggle notebook:
# results that are ready on Kaggle are put into Drive; if work is left, everything the notebook needs goes to a private Kaggle dataset.
# Needs the Colab secret KAGGLE_API_TOKEN (key symbol on the left, "Notebook access" on). Never write the token into a cell.
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from google.colab import drive, userdata

REPO = "https://github.com/vibhukalpitha/Agentic-AI-Based-Market-Intelligence-Framework-For-Bitcoin-and-Ethereum-Trading"
BRANCH = "Component03-new"
CODE = "/content/c03_code"
APP = CODE + "/component_03"
DATASET, NOTEBOOK = "c03-integrity-work", "c03-refresh"          # names on Kaggle

drive.mount("/content/drive")
DATA = "/content/drive/MyDrive/integritysense_data"
os.environ.update(C03_RUNTIME="colab", C03_DATA_DIR=DATA, PYTHONUNBUFFERED="1")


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
must(sh(sys.executable, "-m", "pip", "install", "-q", "-e", APP, "kagglehub>=1.0"), "install")

try:
    os.environ["KAGGLE_API_TOKEN"] = userdata.get("KAGGLE_API_TOKEN").strip()          # stays in this runtime
except Exception as e:
    raise SystemExit(f"STOPPED: the secret KAGGLE_API_TOKEN is missing or has no notebook access ({type(e).__name__}).")
import kagglehub

user = kagglehub.whoami(verbose=False)["username"]

# 1. results that are ready
got, done = Path("/content/from_kaggle"), False
shutil.rmtree(got, ignore_errors=True)
try:
    kagglehub.notebook_output_download(f"{user}/{NOTEBOOK}", output_dir=str(got), force_download=True)
except Exception as e:
    print(f"no results on Kaggle yet ({type(e).__name__})")
state = got / "c03_state.json"
if state.exists():
    done, seen = json.loads(state.read_text())["finished"], Path(DATA) / "models" / "kaggle_state.json"
    if seen.exists() and seen.read_text() == state.read_text():
        print("these results are in Drive already")
    else:
        must(c03("move", "merge", "--file", str(got / "c03_results.bin")), "taking over the results (run the cell again)")
        shutil.copy(state, seen)
    text = (got / "c03_log.txt").read_text()
    print(text[text.index("# S4 Integrity Score"):] if done else text[-10_000:])

# 2. work that is left
if done:
    print("ALL DONE: the results are in Drive. Copy everything from '# S4 Integrity Score' to here and send it to Claude.")
else:
    out = Path("/content/to_kaggle")
    shutil.rmtree(out, ignore_errors=True)
    must(c03("move", "pack", "--file", str(out / "c03_work.bin")), "packing")
    kagglehub.dataset_upload(f"{user}/{DATASET}", str(out), version_notes="C03 scoring work")
    print(f"SENT: the private dataset {DATASET} is on Kaggle (it needs a few minutes there). Now run the Kaggle notebook.")

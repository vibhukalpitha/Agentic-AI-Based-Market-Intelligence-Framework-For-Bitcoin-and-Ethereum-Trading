# C03: the bridge between Drive and Kaggle (CPU runtime, nothing goes through the laptop). Run it before and after the Kaggle notebook:
# results that are ready on Kaggle are put into Drive; if work is left, everything the notebook needs goes to a private Kaggle dataset.
# JOB "realbtc" = protocol B1: sends the training, takes the models back and then measures the cases here, once.
# JOB "orderbook" = protocol L2, section 8 (the arms that Colab did not finish), JOB "test" = protocol T1 (also builds the F8 and placebo days first, about 40 minutes), JOB "refresh" = protocols M3 to M5.
# If Kaggle cannot be read: put c03_results.bin, c03_state.json and c03_log.txt into integritysense_data/from_kaggle_<JOB> in Drive and run it again.
# Needs the Colab secret KAGGLE_API_TOKEN (key symbol on the left, "Notebook access" on). Never write the token into a cell.
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from google.colab import drive, userdata

JOB = "realbtc"
SEND_AGAIN = False                                 # True: pack and send the work again although results are expected
REPO = "https://github.com/vibhukalpitha/Agentic-AI-Based-Market-Intelligence-Framework-For-Bitcoin-and-Ethereum-Trading"
BRANCH = "Component03-new"
CODE = "/content/c03_code"
APP = CODE + "/component_03"
DATASET, SAVED, NOTEBOOK, FILE, NOTE, TITLE = {         # names on Kaggle, name of the packed file, note in Drive, first line of the result
    "refresh": ("c03-integrity-work", "c03-integrity-results", "c03-refresh", "c03_work.bin", "kaggle_state.json", "# S4 Integrity Score"),
    "orderbook": ("c03-orderbook-work", "c03-orderbook-results", "c03-orderbook", "c03_orderbook.bin", "kaggle_orderbook_state.json", "# L2 improvement round"),
    "realbtc": ("c03-realbtc-work", "c03-realbtc-results", "c03-realbtc", "c03_realbtc.bin", "kaggle_realbtc_state.json", "READY: the models that never saw"),
    "test": ("c03-integrity-test", "c03-integrity-test-results", "c03-test", "c03_test.bin", "kaggle_test_state.json", "# TEST (protocol T1"),
}[JOB]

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
must(sh(sys.executable, "-m", "pip", "install", "-q", "-e", APP + {"orderbook": "[models,orderbook]", "realbtc": "[models]"}.get(JOB, ""), "kagglehub>=1.0"), "install")

try:
    os.environ["KAGGLE_API_TOKEN"] = userdata.get("KAGGLE_API_TOKEN").strip()          # stays in this runtime
except Exception as e:
    raise SystemExit(f"STOPPED: the secret KAGGLE_API_TOKEN is missing or has no notebook access ({type(e).__name__}).")
import kagglehub

user = kagglehub.whoami(verbose=False)["username"]

sent = Path(DATA) / "models" / f"kaggle_sent_{JOB}.txt"          # written after the work was sent; from then on results are expected
expected = JOB == "refresh" or sent.exists()                            # the refresh work was sent on 2026-12-27


def dataset(name, output_dir, **k):
    """The whole dataset, or its three files one by one: on 2026-12-27 the whole one gave a 404 although it was saved."""
    try:
        return kagglehub.dataset_download(name, output_dir=output_dir, **k)
    except Exception as e:
        print(f"whole dataset: {type(e).__name__}, now file by file")
        for f in ("c03_results.bin", "c03_log.txt", "c03_state.json"):
            kagglehub.dataset_download(name, path=f, output_dir=output_dir, **k)


def finished(folder):
    f = folder / "c03_state.json"
    return f.exists() and json.loads(f.read_text())["finished"]


def fetch(name, load, tries):
    """Download into its own folder. Kaggle needs some minutes before a new version can be read, so it is tried again. True if it worked."""
    for k in range(tries):
        try:
            shutil.rmtree(place / name, ignore_errors=True)
            load(f"{user}/{name}", output_dir=str(place / name), force_download=True)
            return True
        except Exception as e:
            print(f"cannot read {name}: {type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}")
            if k + 1 < tries:
                print("trying again in one minute")
                time.sleep(60)
    return False


# 1. results that are ready
place, done = Path("/content/from_kaggle"), False
shutil.rmtree(place, ignore_errors=True)
by_hand = Path(DATA) / f"from_kaggle_{JOB}"                                # last way: the three files of the notebook, put there by hand
if (by_hand / "c03_state.json").exists():
    shutil.copytree(by_hand, place / "by_hand")
read = (place / "by_hand").exists() or (fetch(NOTEBOOK, kagglehub.notebook_output_download, 1) and finished(place / NOTEBOOK))      # output of a "Save & Run All" run
read = read or fetch(SAVED + "-final", dataset, 1) or fetch(SAVED, dataset, 5 if expected else 1)
if expected and not read and not SEND_AGAIN and not list(place.glob("*/c03_state.json")):
    raise SystemExit(f"STOPPED: the work was sent before, but {SAVED} cannot be read. Nothing was changed. If the notebook has already run, do not run it again; "
                     "copy the lines above to Claude. If it has never run, run it now.")
states = sorted(place.glob("*/c03_state.json"), key=lambda f: json.loads(f.read_text())["when"])
if states:
    state = states[-1]
    got = state.parent
    print(f"newest results: {got.name}, {json.loads(state.read_text())}")
    done, seen = json.loads(state.read_text())["finished"], Path(DATA) / "models" / NOTE
    if seen.exists() and seen.read_text() == state.read_text():
        print("these results are in Drive already")
    else:
        must(c03("move", "merge", "--file", str(got / "c03_results.bin")), "taking over the results (run the cell again)")
        shutil.copy(state, seen)
    text = (got / "c03_log.txt").read_text()
    print(text[text.index(TITLE):] if done else text[-10_000:])

# 2. work that is left
if done:
    if JOB == "test":
        c03("score", "placebo")                                            # shows the stored result
    if JOB == "orderbook":
        must(c03("orderbook", "pack"), "packing for the laptop")
    if JOB == "realbtc":
        must(c03("realbtc", "measure"), "measuring (run the cell again)")
    print("ALL DONE: the results are in Drive. Copy everything from '" + TITLE + "' to here and send it to Claude.")
else:
    out = Path("/content/to_kaggle")
    shutil.rmtree(out, ignore_errors=True)
    if JOB == "test":
        for kind in ("--fake-breakout", "--placebo"):
            must(c03("synth", "days", kind, "--allow-download", "--raw-dir", "/content"), f"building the days {kind} (run the cell again)")
    must(c03("move", "pack", "--file", str(out / FILE), *({"test": ["--test"], "orderbook": ["--orderbook"], "realbtc": ["--real-btc"]}.get(JOB, []))), "packing")
    kagglehub.dataset_upload(f"{user}/{DATASET}", str(out), version_notes=f"C03 {JOB}")
    sent.write_text(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))
    print(f"SENT: the private dataset {DATASET} is on Kaggle (it needs a few minutes there). Now run the Kaggle notebook.")

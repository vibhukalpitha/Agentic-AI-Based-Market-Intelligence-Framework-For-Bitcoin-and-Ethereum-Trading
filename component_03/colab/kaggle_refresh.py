# C03 S4 on Kaggle, protocols M3, M4 and M5: the same work as colab/s4_refresh.py. The TEST period is not in the data and stays closed.
# Settings on the right: Accelerator "GPU T4 x2", Internet on, input dataset c03-integrity-work. Name of the notebook: c03-refresh.
# Start it with "Save Version" > "Save & Run All (Commit)": it runs without the browser. It stops itself before the 12 hours are over and keeps
# what is finished; colab/kaggle_bridge.py takes the results to Drive.
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

START, HOURS = time.time(), 11.0
REPO = "https://github.com/vibhukalpitha/Agentic-AI-Based-Market-Intelligence-Framework-For-Bitcoin-and-Ethereum-Trading"
BRANCH = "Component03-new"
CODE, DATA, OUT = "/tmp/c03_code", "/tmp/c03_data", Path("/kaggle/working")
APP = CODE + "/component_03"
os.environ.update(C03_RUNTIME="kaggle", C03_DATA_DIR=DATA, PYTHONUNBUFFERED="1")
LOG = open(OUT / "c03_log.txt", "w")


def say(line):
    print(line, end="", flush=True)
    LOG.write(line)
    LOG.flush()


def sh(*cmd, cwd=None, limit=True):
    """Run one command and show its output live; it is stopped when the time is over."""
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    timer = threading.Timer(max(START + HOURS * 3600 - time.time(), 1), lambda: os.killpg(p.pid, signal.SIGKILL)) if limit else None
    if timer:
        timer.start()
    for line in p.stdout:
        say(line)
    if timer:
        timer.cancel()
    return p.wait()


def c03(*args, limit=True):
    return sh(sys.executable, "-m", "c03", *args, cwd=APP, limit=limit)


def prepare():
    """What went wrong before the work could start, or None."""
    if not shutil.which("nvidia-smi") or sh("nvidia-smi", "-L"):
        return "no GPU: Settings > Accelerator > GPU T4 x2"
    if not os.path.isdir(CODE) and sh("git", "clone", "-q", "--depth", "1", "-b", BRANCH, REPO, CODE):
        return "clone failed: Settings > Internet on?"
    sh("git", "log", "-1", "--format=code version: %h %s", cwd=CODE)
    if sh(sys.executable, "-m", "pip", "install", "-q", "-e", APP + "[models]"):
        return "install failed"
    if sh(sys.executable, "-c", "import torch; print('torch', torch.__version__, torch.cuda.get_device_name()); torch.ones(9, device='cuda').sum().item()"):
        return "torch cannot use the GPU"
    work = sorted(Path("/kaggle/input").rglob("c03_work.bin"))
    if not work:
        return "input dataset c03-integrity-work is missing: Add Input > Your Work > Datasets"
    return "unpacking failed" if c03("move", "unpack", "--file", str(work[0])) else None


STEPS = (("models", "relations"), ("models", "scan"), ("score", "dev"), ("models", "refresh"), ("score", "refresh"), ("score", "pack"))
problem = prepare()
if problem is None:
    failed = next((" ".join(s) for s in STEPS if c03(*s)), None)
    late = time.time() - START >= HOURS * 3600
    c03("move", "results", "--file", str(OUT / "c03_results.bin"), limit=False)
    (OUT / "c03_state.json").write_text(json.dumps({"finished": failed is None, "stopped_in": failed, "when": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}))
    problem = failed and (f"the time was over in `{failed}`" if late else f"`{failed}` failed")
say(f"NOT FINISHED: {problem}. Run the bridge cell on Colab and send its output to Claude.\n" if problem else "FINISHED. Now run the bridge cell on Colab.\n")
LOG.close()

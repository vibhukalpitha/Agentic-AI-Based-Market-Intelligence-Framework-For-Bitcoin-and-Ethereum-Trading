# C03 on Kaggle. JOB "realbtc" = protocol B1: train the models that never saw the days of the false news. Nothing is scored here; the bridge cell on Colab measures.
# JOB "orderbook" = protocol L2, section 8: train the larger order-book transformers that Colab did not finish, compare them on TUNE. The order-book TEST days are not in its data.
# JOB "test" = protocol T1: train the models of the TEST months, then open TEST once.
# The placebo check on DEV comes first; if it fails, the job stops there and TEST stays closed.
# JOB "refresh" = protocols M3, M4 and M5 (done on 2026-12-27; TEST is not in its data).
# Settings on the right: Accelerator "GPU T4 x2", Internet on, input dataset c03-realbtc-work (JOB "orderbook": c03-orderbook-work, JOB "test": c03-integrity-test, JOB "refresh": c03-integrity-work).
# Add-ons > Secrets: KAGGLE_API_TOKEN, attached to this notebook. Never write the token into a cell.
# Run it with "Save Version" > "Save & Run All (Commit)": the browser may be closed, and the output of such a run could always be read from Colab. Every 20 minutes the finished models go to the private
# dataset c03-realbtc-results (JOB "orderbook": c03-orderbook-results, JOB "test": c03-integrity-test-results). If the session is lost, run the cell again: it goes on from there. colab/kaggle_bridge.py takes everything to Drive.
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

JOB = "realbtc"
START, HOURS, SAVE_EVERY = time.time(), 11.0, 20 * 60
REPO = "https://github.com/vibhukalpitha/Agentic-AI-Based-Market-Intelligence-Framework-For-Bitcoin-and-Ethereum-Trading"
BRANCH = "Component03-new"
CODE, DATA, OUT = "/tmp/c03_code", "/tmp/c03_data", Path("/kaggle/working")
APP = CODE + "/component_03"
os.environ.update(C03_RUNTIME="kaggle", C03_DATA_DIR=DATA, PYTHONUNBUFFERED="1")
LOG = open(OUT / "c03_log.txt", "w")
NOTEBOOK = {"realbtc": "c03-realbtc", "orderbook": "c03-orderbook", "refresh": "c03-refresh", "test": "c03-test"}[JOB]                               # name of this notebook
SAVED = {"realbtc": "c03-realbtc-results", "orderbook": "c03-orderbook-results", "refresh": "c03-integrity-results", "test": "c03-integrity-test-results"}[JOB]      # private dataset with everything that is finished
INPUT = {"realbtc": "c03_realbtc.bin", "orderbook": "c03_orderbook.bin", "refresh": "c03_work.bin", "test": "c03_test.bin"}[JOB]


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
    try:
        for line in p.stdout:
            say(line)
        return p.wait()
    finally:                                       # also when the cell is stopped by hand
        if timer:
            timer.cancel()
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)


def c03(*args, limit=True):
    return sh(sys.executable, "-m", "c03", *args, cwd=APP, limit=limit)


def token():
    """The secret of this notebook; None if it is not attached."""
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("KAGGLE_API_TOKEN").strip()
    except Exception:
        return None


def kaggle(code, *args):
    """Run a few lines with kagglehub in an own process. Only that process gets the token, and it uses the token instead of the notebook's own rights."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("KAGGLE_")} | {"KAGGLE_API_TOKEN": TOKEN, "DISABLE_KAGGLE_CACHE": "1"}
    code = "import sys, kagglehub\nplace = kagglehub.whoami(verbose=False)['username'] + '/' + sys.argv[1]\n" + code
    return subprocess.run([sys.executable, "-c", code, SAVED, *map(str, args)], env=env, capture_output=True, text=True, timeout=1200)


def save(finished=False, stopped_in="still running"):
    """Everything new goes to /kaggle/working and to the private dataset. True if it arrived there."""
    with SAVING:
        state = {"finished": finished, "stopped_in": stopped_in, "when": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
        try:
            new = subprocess.run([sys.executable, "-m", "c03", "move", "results", "--file", str(OUT / "c03_results.bin")], cwd=APP, capture_output=True, text=True)
            if new.returncode:                     # a model was being replaced at this moment; the next save has it
                say(f"not saved this time: {new.stderr.strip()[-300:]}\n")
                return False
            (OUT / "c03_state.json").write_text(json.dumps(state))
            if not TOKEN:
                return False
            box = Path("/tmp/c03_box")
            shutil.rmtree(box, ignore_errors=True)
            box.mkdir()
            for name in ("c03_results.bin", "c03_state.json", "c03_log.txt"):
                shutil.copy(OUT / name, box / name)
            sent = kaggle("kagglehub.dataset_upload(place, sys.argv[2], version_notes='C03 results')", box)
            if finished:                           # once more as a dataset of its own: on 2026-12-27 the newest of 19 versions could not be read for a long time
                last = kaggle("kagglehub.dataset_upload(place + '-final', sys.argv[2], version_notes='C03 final results')", box)
                say(f"[saved to {SAVED}-final]\n" if last.returncode == 0 else f"no final copy: {last.stderr.strip()[-300:]}\n")
            say(f"[saved to {SAVED}: {new.stdout.strip()}]\n" if sent.returncode == 0 else f"not saved on Kaggle: {sent.stderr.strip()[-600:]}\n")
            return sent.returncode == 0
        except Exception as e:
            say(f"not saved this time: {type(e).__name__}\n")
            return False


def restore():
    """Finished models of a session that was lost."""
    if not TOKEN:
        return
    files, why = [], ""
    for code in ("print('PLACE', kagglehub.dataset_download(place, force_download=True))", "print('PLACE', kagglehub.notebook_output_download(place.split('/')[0] + '/' + sys.argv[2], force_download=True))"):
        got = kaggle(code, NOTEBOOK)                                                   # the dataset, or the output of an earlier "Save & Run All"
        files += [Path(x[6:]) / "c03_results.bin" for x in got.stdout.splitlines() if x.startswith("PLACE ")]
        why = why or got.stderr.strip()
    file = max((f for f in files if f.exists() and (f.parent / "c03_state.json").exists()), key=lambda f: json.loads((f.parent / "c03_state.json").read_text())["when"], default=None)
    if file:
        c03("move", "merge", "--file", str(file))
        (Path(DATA) / "models" / "moved_in.json").unlink(missing_ok=True)      # that list belongs to Drive
    else:
        say(f"nothing saved from an earlier session ({(why.splitlines() or ['empty'])[-1][:200]})\n")


def prepare():
    """What went wrong before the work could start, or None."""
    if not shutil.which("nvidia-smi") or sh("nvidia-smi", "-L"):
        return "no GPU: Settings > Accelerator > GPU T4 x2"
    if not os.path.isdir(CODE) and sh("git", "clone", "-q", "--depth", "1", "-b", BRANCH, REPO, CODE):
        return "clone failed: Settings > Internet on?"
    sh("git", "log", "-1", "--format=code version: %h %s", cwd=CODE)
    if sh(sys.executable, "-m", "pip", "install", "-q", "-e", APP + "[models,orderbook]", "kagglehub>=1.0"):
        return "install failed"
    if sh(sys.executable, "-c", "import torch; print('torch', torch.__version__, torch.cuda.get_device_name()); torch.ones(9, device='cuda').sum().item()"):
        return "torch cannot use the GPU"
    work = sorted(Path("/kaggle/input").rglob(INPUT))
    if not work:
        return f"the input dataset with {INPUT} is missing: Add Input > Your Work > Datasets"
    fresh = not os.path.exists(DATA)
    if c03("move", "unpack", "--file", str(work[0])):
        return "unpacking failed"
    if fresh:
        restore()
    by_hand = os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "Interactive") == "Interactive"
    if not save() and by_hand:                     # better to stop now than to lose hours
        return "the results cannot be saved outside this session. Add-ons > Secrets: add KAGGLE_API_TOKEN and attach it to this notebook"
    return None


STEPS = {"realbtc": (("realbtc", "train"),),
         "orderbook": (("orderbook", "arms"),),
         "refresh": (("models", "relations"), ("models", "scan"), ("score", "dev"), ("models", "refresh"), ("score", "refresh"), ("score", "pack")),
         "test": (("score", "placebo"), ("models", "test_months"), ("score", "test"), ("score", "pack"))}[JOB]
subprocess.run(["pkill", "-9", "-f", "--", "-m c03 "])      # what an earlier, stopped cell of this notebook left running
TOKEN, SAVING, OVER = token(), threading.Lock(), threading.Event()


def keep_saving():
    while not OVER.wait(SAVE_EVERY):
        save()


problem = prepare()
if problem is None:
    threading.Thread(target=keep_saving, daemon=True).start()
    try:
        failed = next((" ".join(s) for s in STEPS if c03(*s)), None)
    finally:
        OVER.set()
    late = time.time() - START >= HOURS * 3600
    if not save(failed is None, failed) and TOKEN:
        time.sleep(60)
        save(failed is None, failed)
    problem = failed and (f"the time was over in `{failed}`" if late else f"`{failed}` failed")
say(f"NOT FINISHED: {problem}. Copy the lines above to Claude.\n" if problem else "FINISHED. Now run the bridge cell on Colab.\n")
LOG.close()

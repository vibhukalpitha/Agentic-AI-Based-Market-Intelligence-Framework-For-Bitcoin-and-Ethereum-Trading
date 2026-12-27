"""Keeps the scores of slow detectors on disk while `score dev` or `score test` runs, so a stopped run goes on where it was.

A score is found again by the content of the model files and of the windows, never by a name or a date: another model or other data is
always computed new. The two outputs of the sequence transformer are computed together and used one after the other.
"""
import hashlib
import logging
import os
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("c03.scoring")
SLOW = 0.5          # seconds; faster parts are cheaper to compute again than to read back


def fingerprint(folder):
    """Content of a stored model."""
    h = hashlib.blake2b(digest_size=16)
    for f in sorted(Path(folder).iterdir()):
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()


class Store:
    def __init__(self, folder, earlier=()):
        """`earlier`: folders of earlier, stopped rounds that are read but not changed."""
        self.places = [Path(folder), *map(Path, earlier)]
        self.folder, self.pairs, self.windows, self.told = Path(folder), {}, 0, time.time()

    def get(self, key, compute, keep):
        """The stored value of `key`, or a new one. `keep`: also hold it in memory for the second output."""
        if key in self.pairs:
            return self.pairs[key]
        f = self.folder / f"{key}.npy"
        ready = next((p / f.name for p in self.places if (p / f.name).exists()), None)
        if ready:
            out = np.load(ready)
        else:
            t = time.time()
            out = compute()
            if time.time() - t > SLOW:
                self.folder.mkdir(parents=True, exist_ok=True)
                part = f.with_suffix(".part")
                with open(part, "wb") as g:
                    np.save(g, out)
                os.replace(part, f)              # a stopped run never leaves half a file under the real name
        self.windows += len(out)
        if time.time() - self.told > 120:
            self.told = time.time()
            log.info("still scoring, %.1f million windows done", self.windows / 1e6)
        if keep:
            self.pairs[key] = out
        return out

    def clear(self):
        """Remove the part files of a finished run."""
        self.pairs = {}
        for f in self.folder.glob("*.*"):
            if f.suffix in (".npy", ".part"):
                f.unlink()
        if self.folder.exists() and not any(self.folder.iterdir()):
            self.folder.rmdir()


class Saved:
    """A detector whose scores go through the store."""

    def __init__(self, model, mark, store):
        self.model, self.mark, self.store = model, mark, store
        self.minutes = getattr(model, "minutes", None)
        self.output = getattr(model, "k", None)               # which output of the sequence transformer, None for the others

    def score(self, x):
        h = hashlib.blake2b(f"{self.mark} {x.shape}".encode(), digest_size=16)
        h.update(np.ascontiguousarray(x[:, -1]))
        h.update(x.sum(axis=(1, 2), dtype=np.float64))        # every value of the window counts, faster than reading all bytes
        both = self.output is not None
        out = self.store.get(h.hexdigest(), lambda: self.model.model.both(x) if both else self.model.score(x), keep=both)
        return out[:, self.output] if both else out

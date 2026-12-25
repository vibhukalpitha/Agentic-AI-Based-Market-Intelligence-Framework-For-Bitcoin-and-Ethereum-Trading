"""Hashes used for checksums and for reproducibility records."""
import hashlib
import json


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_config(cfg):
    """Same settings give the same hash, whatever the key order in the YAML file."""
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()

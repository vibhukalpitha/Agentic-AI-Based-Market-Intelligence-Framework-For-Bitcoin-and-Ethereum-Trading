"""Load configs/*.yaml, with overrides from the environment.

C03_CFG__<FILE>__<KEY>__<SUBKEY>=value replaces one existing value, for example
C03_CFG__API__PORT=8010. An override that matches no key is an error, so typos never pass silently.
"""
import os

import yaml

from c03.common import paths

PREFIX = "C03_CFG__"
NAMES = ("data", "features", "models", "scoring", "splits", "synth", "extension", "fake_breakout", "placebo", "unseen", "relations", "refresh", "scan", "orderbook", "orderbook_detector", "evidence", "release", "impact", "pattern", "validation", "rehearsal", "pump_lists", "version2", "version2_round2", "version2_choice", "december", "real_btc", "api")


def load(name):
    if name not in NAMES:
        raise paths.SettingError(f"unknown config '{name}', expected one of {', '.join(NAMES)}")
    file = paths.config_dir() / f"{name}.yaml"
    if not file.is_file():
        raise paths.SettingError(f"config file not found: {file}")
    cfg = yaml.safe_load(file.read_text(encoding="utf-8"))
    for var, raw in sorted(os.environ.items()):
        if var.upper().startswith(f"{PREFIX}{name.upper()}__"):
            _override(cfg, var, var[len(PREFIX):].split("__")[1:], yaml.safe_load(raw))
    return cfg


def _override(cfg, var, keys, value):
    node = cfg
    for i, key in enumerate(keys):
        match = next((k for k in node if str(k).lower() == key.lower()), None) if isinstance(node, dict) else None
        if match is None:
            raise paths.SettingError(f"{var} does not match any setting")
        if i == len(keys) - 1:
            node[match] = value
        else:
            node = node[match]


def load_all():
    return {name: load(name) for name in NAMES}

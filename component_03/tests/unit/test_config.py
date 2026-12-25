import datetime as dt

import pytest

from c03 import cli
from c03.common import config, paths
from c03.common.hashing import sha256_config
from c03.data import barstore

# taken before the shared fixture replaces it
load_env_file = paths.load_env_file


def test_all_configs_load_and_have_a_status():
    assert all(c["status"] in {"active", "proposal", "frozen"} for c in config.load_all().values())


def test_config_and_code_agree_on_large_trades():
    tiers = config.load("data")["bar_store"]["large_trade_tiers"]
    assert {s: tuple(t) for s, t in tiers.items()} == barstore.LARGE_TIERS


def test_splits_are_in_order_without_overlap():
    splits = list(config.load("splits")["splits"].values())
    for a, b in zip(splits, splits[1:]):
        assert dt.date.fromisoformat(a["start"]) <= dt.date.fromisoformat(a["end"]) < dt.date.fromisoformat(b["start"])


def test_environment_overrides_one_value(monkeypatch):
    monkeypatch.setenv("C03_CFG__SCORING__P_LEVELS__ALERT", "0.002")
    assert config.load("scoring")["p_levels"] == {"watch": 0.01, "alert": 0.002}


def test_mistyped_override_is_an_error(monkeypatch):
    monkeypatch.setenv("C03_CFG__API__PROT", "1")
    with pytest.raises(paths.SettingError):
        config.load("api")


def test_unset_data_folder_gives_a_clear_error(capsys):
    assert cli.main(["info"]) == 1
    assert "C03_DATA_DIR" in capsys.readouterr().err


def test_env_file_fills_gaps_only(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("# note\nC03_DATA_DIR=D:\\data\nC03_MODELS_DIR=from_file\n", encoding="utf-8")
    monkeypatch.setenv("C03_DATA_DIR", "")          # registers cleanup
    monkeypatch.delenv("C03_DATA_DIR")
    monkeypatch.setenv("C03_MODELS_DIR", "from_env")
    load_env_file(f)
    assert str(paths.data_dir()) == "D:\\data" and str(paths.models_dir()) == "from_env"


def test_config_hash_ignores_key_order():
    assert sha256_config({"a": 1, "b": 2}) == sha256_config({"b": 2, "a": 1}) != sha256_config({"a": 1, "b": 3})

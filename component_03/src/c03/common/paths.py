"""Where things live. Data and models are always outside git and come from the environment."""
import os
from pathlib import Path

COMPONENT_ROOT = Path(__file__).resolve().parents[3]


class SettingError(RuntimeError):
    """A required setting is missing or wrong."""


def load_env_file(path=None):
    """Read component_03/.env if it exists. Real environment variables always win."""
    path = Path(path) if path else COMPONENT_ROOT / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def config_dir():
    return Path(os.environ.get("C03_CONFIG_DIR") or COMPONENT_ROOT / "configs")


def _required(name):
    value = os.environ.get(name)
    if not value:
        raise SettingError(f"{name} is not set. Copy .env.example to .env and fill it in, or set the variable.")
    return Path(value)


def data_dir():
    return _required("C03_DATA_DIR")


def injected_dir(kind=False):
    """False: the days of synth.yaml, True: the extra TRAIN days, "fake_breakout": the days of F8, "placebo": almost nothing planted, "december": the days of protocol N2."""
    return data_dir() / ("barstore_v2_injected" + {False: "", True: "_extra", "fake_breakout": "_fake_breakout", "placebo": "_placebo", "december": "_december"}[kind])


def models_dir():
    return Path(os.environ["C03_MODELS_DIR"]) if os.environ.get("C03_MODELS_DIR") else data_dir() / "models"

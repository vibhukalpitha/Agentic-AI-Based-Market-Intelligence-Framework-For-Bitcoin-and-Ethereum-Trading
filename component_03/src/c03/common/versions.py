"""Library versions, stored with every result: the same seed can give other folds in another version."""
import platform
from importlib import metadata


def libraries():
    out = {"python": platform.python_version()}
    for name in ("numpy", "pandas", "scikit-learn", "torch", "xgboost"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out

"""Make one small zip on Colab, so the laptop downloads a single file (bars_1m only, never bars_1s)."""
import os
import zipfile
from pathlib import Path


def pack_1m(store, out):
    store, out = Path(store), Path(out)
    files = sorted((store / "bars_1m").rglob("*.parquet")) + sorted((store / "manifest").glob("*.jsonl"))
    if not any(f.suffix == ".parquet" for f in files):
        raise FileNotFoundError(f"no bars_1m files in {store}")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:      # parquet is already compressed
        for f in files:
            z.write(f, Path("barstore_v2") / f.relative_to(store))
    os.replace(tmp, out)
    return len(files), out.stat().st_size

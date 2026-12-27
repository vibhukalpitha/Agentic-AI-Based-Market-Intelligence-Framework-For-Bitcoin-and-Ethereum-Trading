# C03 order book check (no GPU needed, nothing is trained, nothing is stored on Drive).
# Downloads 8 single hours of Binance spot order books from CryptoHFTData and prints how large, complete and detailed they are.
import io
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

URL = "https://api.cryptohftdata.com/v1/download"
# hours of the TEST period are only measured here (size, gaps), no score is computed
HOURS = [("2025-07-15", 3), ("2025-10-10", 21), ("2026-03-10", 14), ("2026-11-20", 14)]         # quiet, crash, two usual busy hours



def unpack(raw):
    """Older files come inside an extra zstd wrapper (as the provider's own Python package handles them)."""
    return pa.CompressedInputStream(pa.BufferReader(raw), "zstd").read() if raw[:4] == b"\x28\xb5\x2f\xfd" else raw


rows = []
for symbol in ("BTCUSDT", "ETHUSDT"):
    for date, hour in HOURS:
        name, t0 = f"binance_spot/{date}/{hour:02d}/{symbol}_orderbook.parquet", time.time()
        r = requests.get(URL, params={"file": name}, timeout=600)
        if r.status_code != 200:
            print(name, "-> HTTP", r.status_code, r.text[:200])
            continue
        seconds, raw = time.time() - t0, unpack(r.content)
        if raw[:4] != b"PAR1":
            print(name, "-> not a parquet file:", r.headers.get("content-type"), len(raw), "bytes, starts with", raw[:200])
            continue
        b = pd.read_parquet(io.BytesIO(raw), columns=["received_time", "event_type", "side", "price", "quantity", "order_count"])
        if not rows:
            print("columns:", pq.read_schema(io.BytesIO(raw)).names)
            print(b.head(3).to_string())
        up, snap = b[b.event_type == "update"], b[b.event_type == "snapshot"]
        price, qty = up.price.astype(float), up.quantity.astype(float)
        times = np.sort(up.received_time.unique()) / 1e9
        mid = price.median()
        rows.append({"file": f"{symbol} {date} {hour:02d}h", "MB": round(len(r.content) / 1e6, 1), "wrapped": raw is not r.content, "seconds": round(seconds), "rows": len(b), "snapshot rows": len(snap),
                     "snapshots": snap.received_time.nunique(), "ms between updates": round(float(np.median(np.diff(times))) * 1000), "longest gap s": round(float(np.diff(times).max()), 1),
                     "minutes covered": int((times // 60).max() - (times // 60).min() + 1), "removed levels %": round(100 * float((qty == 0).mean()), 1),
                     "within 0.1% of price %": round(100 * float(((price / mid - 1).abs() < 0.001).mean()), 1), "order_count known": bool(b.order_count.notna().any())})
        del b, up, snap, raw
        time.sleep(1)
if rows:
    t = pd.DataFrame(rows)
    print(t.T.to_string())
    print(f"one coin-day is about {24 * t.MB.mean() / 1000:.1f} GB")
print("ALL DONE: copy everything above to Claude.")

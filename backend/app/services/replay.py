from __future__ import annotations
import time
from collections.abc import Iterator
import pandas as pd

def replay_csv(path: str, interval_seconds: float = 0.25, limit: int | None = None) -> Iterator[dict]:
    if interval_seconds < 0:
        raise ValueError("interval_seconds must be >= 0")
    frame = pd.read_csv(path, low_memory=False)
    emitted = 0
    for record in frame.to_dict(orient="records"):
        yield {str(k): _json_safe(v) for k, v in record.items()}
        emitted += 1
        if limit is not None and emitted >= limit:
            break
        if interval_seconds:
            time.sleep(interval_seconds)

def _json_safe(value):
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value

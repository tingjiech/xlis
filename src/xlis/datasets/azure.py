"""Azure LLM inference traces (https://github.com/Azure/AzurePublicDataset)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def load_arrivals(path) -> np.ndarray:
    """Sorted arrival times in seconds relative to the first request."""
    t = pd.read_csv(path)
    ts = pd.to_datetime(t.TIMESTAMP)
    return np.sort((ts - ts.min()).dt.total_seconds().values)


def extract_window(path, start: str, end: str, chunksize: int = 2_000_000) -> np.ndarray:
    """Arrival times (seconds from the first request) of a time window of a large trace, read in chunks."""
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    keep = []
    for chunk in pd.read_csv(path, usecols=["TIMESTAMP"], chunksize=chunksize):
        ts = pd.to_datetime(chunk.TIMESTAMP, utc=True, format="ISO8601")
        m = (ts >= start_ts) & (ts < end_ts)
        if m.any():
            keep.append(ts[m])
        if ts.iloc[-1] >= end_ts:
            break
    ts = pd.concat(keep).sort_values()
    return (ts - ts.iloc[0]).dt.total_seconds().values

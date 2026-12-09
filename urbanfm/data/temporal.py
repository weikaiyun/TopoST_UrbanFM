"""Select continuous windows without changing row order or stride anchors."""

from __future__ import annotations

import numpy as np


def normal_time_interval(timestamps):
    """Return the most common positive interval (five minutes in current pools)."""
    deltas = np.diff(np.asarray(timestamps, dtype="datetime64[ns]"))
    positive = deltas[deltas > np.timedelta64(0, "ns")]
    if not positive.size:
        return np.timedelta64(5, "m")
    intervals, counts = np.unique(positive, return_counts=True)
    return intervals[counts.argmax()]


def continuous_window_starts(starts, temporal_window: int, timestamps, *, interval=None):
    """Keep candidates whose internal timestamp differences equal the cadence.

    Prefix counts let every window check its internal edges without scanning the
    timestamps again. Gap edges at either boundary do not belong to the window.
    """
    if temporal_window <= 0:
        raise ValueError("temporal window must be positive")
    if not len(starts):
        return starts
    values = np.asarray(timestamps, dtype="datetime64[ns]")
    if values.ndim != 1 or np.isnat(values).any():
        raise ValueError("temporal timestamps must be a one-dimensional array without NaT")
    cadence = normal_time_interval(values) if interval is None else interval
    broken = np.diff(values) != cadence
    if not broken.any():
        return starts
    prefix = np.concatenate(([0], np.cumsum(broken)))
    candidates = np.asarray(starts, dtype=np.int64)
    valid = prefix[candidates + temporal_window - 1] == prefix[candidates]
    return starts if valid.all() else candidates[valid]

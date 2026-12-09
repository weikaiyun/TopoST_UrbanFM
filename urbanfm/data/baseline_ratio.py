"""Lazy, timestamp-aligned baseline ratios from observed historical values."""

from pathlib import Path

import numpy as np


def validate_ratio_options(use_baseline_ratio, k_days):
    if not isinstance(use_baseline_ratio, bool):
        raise ValueError("use_baseline_ratio must be a boolean")
    if isinstance(k_days, bool) or not isinstance(k_days, int) or k_days < 1:
        raise ValueError("k_days must be a positive integer")


class BaselineRatioHistory:
    """Read only the requested nodes and previous 1..k_days daily slots.

    References inside the current sample are excluded: they may be hidden by
    random reconstruction masks or forecasting. Imputation additionally excludes
    the dataset's synthetic missing observations, including outside the window.
    """

    def __init__(self, values_path, k_days=7):
        validate_ratio_options(True, k_days)
        self.timestamps_path = str(Path(values_path).with_name("timestamps.npy"))
        self.k_days = k_days
        self._timestamps = None

    def __getstate__(self):
        return {**self.__dict__, "_timestamps": None}

    def __call__(self, values, start, stop, nodes, *, excluded=None):
        if self._timestamps is None:
            timestamps = np.load(self.timestamps_path, mmap_mode="r", allow_pickle=False)
            if np.isnat(timestamps).any() or (np.diff(timestamps) <= np.timedelta64(0, "ns")).any():
                raise ValueError("baseline ratio requires strictly increasing timestamps without NaT")
            self._timestamps = timestamps
        timestamps = self._timestamps
        nodes = np.asarray(nodes)
        rows = np.arange(start, stop)
        current = np.asarray(values[rows[:, None], nodes], dtype=np.float64)
        total = np.zeros_like(current)
        count = np.zeros_like(current, dtype=np.int32)
        for day in range(1, self.k_days + 1):
            wanted = timestamps[rows] - np.timedelta64(day, "D")
            lookup = np.searchsorted(timestamps, wanted).clip(max=len(timestamps) - 1)
            matched = ((timestamps[lookup] == wanted) & (lookup < start))[:, None]
            history = np.asarray(values[lookup[:, None], nodes], dtype=np.float64)
            valid = matched & np.isfinite(history)
            if excluded is not None:
                valid &= excluded[lookup[:, None], nodes] == 0
            total += np.where(valid, history, 0)
            count += valid
        baseline = total / np.maximum(count, 1)
        ratio = np.ones_like(current)
        with np.errstate(divide="ignore", invalid="ignore"):
            np.divide(current, baseline + 1e-6, out=ratio, where=count > 0)
        ratio = np.nan_to_num(ratio, nan=1, posinf=10, neginf=.1)
        return np.clip(ratio, .1, 10).astype(np.float32).T[None]

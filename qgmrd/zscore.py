"""Causal expanding-window z-score (paper Algorithm 1): smooth, then score against strictly past values."""

from __future__ import annotations

import numpy as np


def causal_zscore(raw: np.ndarray, w: int = 20, m: int = 60) -> np.ndarray:
    """Causal z-score with ``w``-day smoothing; NaN before ``m`` rows of history."""
    raw = np.asarray(raw, dtype=float)
    T = raw.shape[0]

    # trailing-mean smoothing
    s = np.empty(T)
    for t in range(T):
        lo = max(0, t - w + 1)
        window = raw[lo : t + 1]
        s[t] = np.nanmean(window) if np.isfinite(window).any() else np.nan

    z = np.full(T, np.nan)
    for t in range(m, T):
        past = s[:t]                      # past only, excludes current point
        mu = np.nanmean(past)
        sd = np.nanstd(past)
        if sd > 0:
            z[t] = (s[t] - mu) / sd
    return z

"""One-number summaries of cross-asset coupling (Task 3). All read log returns.

``absorption_ratio_series``       : lambda_1 / trace of rolling corr (Kritzman et al. 2011); sign-invariant.
``risk_aligned_mean_corr_series`` : mean pairwise corr after a fixed sign map; a risk-alignment
                                    measure, not a neutral correlation.
``top_eigvec_loading_series``     : SPY's squared top-eigenvector loading (AR degeneracy check).

The pick between AR and MC is made by the pre-registered diagnostic in ``scripts/``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Fixed a priori: flip the dollar (risk-off) so stress co-movement reads positive. MC only.
SIGN_MAP: dict[str, int] = {"SPY": 1, "GLD": 1, "TLT": 1, "UUP": -1}

CORR_WINDOW = 60  # fixed a priori; 20 days is too noisy for a 4x4 correlation


def rolling_corr_matrices(returns: pd.DataFrame, window: int = CORR_WINDOW) -> np.ndarray:
    """Rolling correlation matrices ``(T, k, k)``; NaN where the lookback is incomplete."""
    R = np.asarray(returns, dtype=float)
    T, k = R.shape
    C = np.full((T, k, k), np.nan)
    for t in range(window - 1, T):
        w = R[t - window + 1 : t + 1]
        if np.isnan(w).any():
            continue
        C[t] = np.corrcoef(w, rowvar=False)
    return C


def absorption_ratio_series(returns: pd.DataFrame, window: int = CORR_WINDOW) -> pd.Series:
    """lambda_1 / trace of the rolling correlation, in [1/k, 1]; near 1 when one factor dominates."""
    C = rolling_corr_matrices(returns, window)
    ar = np.full(len(returns), np.nan)
    for t in range(len(C)):
        if np.isnan(C[t]).any():
            continue
        evals = np.linalg.eigvalsh(C[t])
        ar[t] = evals[-1] / evals.sum()
    return pd.Series(ar, index=returns.index, name="absorption_ratio")


def risk_aligned_mean_corr_series(
    returns: pd.DataFrame, window: int = CORR_WINDOW, sign_map: dict[str, int] = SIGN_MAP
) -> pd.Series:
    """mean_{i<j} s_i s_j C_ij under ``sign_map`` (signed, not absolute)."""
    cols = list(returns.columns)
    missing = [c for c in cols if c not in sign_map]
    if missing:
        raise KeyError(f"sign_map lacks {missing}; have {list(sign_map)}")
    signs = np.array([sign_map[c] for c in cols], dtype=float)
    S = np.outer(signs, signs)
    k = len(cols)
    iu = np.triu_indices(k, k=1)
    C = rolling_corr_matrices(returns, window)
    mc = np.full(len(returns), np.nan)
    for t in range(len(C)):
        if np.isnan(C[t]).any():
            continue
        mc[t] = (S * C[t])[iu].mean()
    return pd.Series(mc, index=returns.index, name="risk_aligned_mean_corr")


def top_eigvec_loading_series(
    returns: pd.DataFrame, asset: str = "SPY", window: int = CORR_WINDOW
) -> pd.Series:
    """Squared top-eigenvector loading on ``asset``; near 1 means AR is just an equity factor."""
    cols = list(returns.columns)
    j = cols.index(asset)
    C = rolling_corr_matrices(returns, window)
    load = np.full(len(returns), np.nan)
    for t in range(len(C)):
        if np.isnan(C[t]).any():
            continue
        _, evecs = np.linalg.eigh(C[t])
        load[t] = evecs[j, -1] ** 2
    return pd.Series(load, index=returns.index, name=f"top_eigvec_{asset}_load2")

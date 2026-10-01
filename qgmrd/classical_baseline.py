"""Raw-feature classical baselines for SLD: same rolling-window change as
``sld_qfi_time_series``, no quantum embedding.

``classical_bures_time_series`` : Bures-Wasserstein distance between Gaussian
                                  fits (Ledoit-Wolf covariance).
``mmd_time_series``             : RBF-kernel MMD^2, no Gaussian assumption.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import sqrtm
from sklearn.covariance import LedoitWolf


def _shrunk_cov(window: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf covariance; a 20-row window is near-singular otherwise."""
    return LedoitWolf().fit(window).covariance_


def bures_wasserstein_distance(
    mu1: np.ndarray, cov1: np.ndarray, mu2: np.ndarray, cov2: np.ndarray
) -> float:
    """Bures-Wasserstein distance between N(mu1, cov1) and N(mu2, cov2)."""
    mean_term = float(np.sum((mu1 - mu2) ** 2))
    c1_sqrt = sqrtm(cov1).real
    cross = sqrtm(c1_sqrt @ cov2 @ c1_sqrt).real
    cov_term = np.trace(cov1) + np.trace(cov2) - 2 * np.trace(cross)
    return float(np.sqrt(max(mean_term + cov_term, 0.0)))


def classical_bures_time_series(X: np.ndarray, window: int = 20) -> np.ndarray:
    """Bures-Wasserstein distance between today's and yesterday's window fits. NaN until ``window`` rows exist."""
    T = X.shape[0]
    out = np.full(T, np.nan)
    prev_mu, prev_cov = None, None
    for t in range(window - 1, T):
        w = X[t - window + 1 : t + 1]
        mu = w.mean(axis=0)
        cov = _shrunk_cov(w)
        if prev_mu is not None:
            out[t] = bures_wasserstein_distance(mu, cov, prev_mu, prev_cov)
        prev_mu, prev_cov = mu, cov
    return out


def _global_gamma(X: np.ndarray, causal_mask: np.ndarray = None,
                  sample_size: int = 400, seed: int = 0) -> float:
    """Median-heuristic RBF bandwidth, fixed once (per-window bandwidth mutes real shifts).

    Causal callers must pass ``causal_mask`` (pre-cutoff rows); without it this leaks look-ahead.
    """
    pool = X if causal_mask is None else X[causal_mask]
    rng = np.random.default_rng(seed)
    n = len(pool)
    idx = rng.choice(n, size=min(sample_size, n), replace=False)
    sample = pool[idx]
    d2 = np.sum((sample[:, None, :] - sample[None, :, :]) ** 2, axis=-1)
    med = np.median(d2[np.triu_indices_from(d2, k=1)])
    return 1.0 / (2.0 * med) if med > 0 else 1.0


def _mmd2(a: np.ndarray, b: np.ndarray, gamma: float) -> float:
    """Biased (V-statistic) MMD^2 with an RBF kernel at a fixed bandwidth."""

    def kern(u, v):
        diff = u[:, None, :] - v[None, :, :]
        return np.exp(-gamma * np.sum(diff ** 2, axis=-1))

    kaa, kbb, kab = kern(a, a), kern(b, b), kern(a, b)
    return float(kaa.mean() + kbb.mean() - 2 * kab.mean())


def mmd_time_series(X: np.ndarray, window: int = 20,
                    causal_mask: np.ndarray = None) -> np.ndarray:
    """MMD^2 between today's and yesterday's window. Pass the pipeline's pre-cutoff mask as ``causal_mask``."""
    gamma = _global_gamma(X, causal_mask=causal_mask)
    T = X.shape[0]
    out = np.full(T, np.nan)
    prev_w = None
    for t in range(window - 1, T):
        w = X[t - window + 1 : t + 1]
        if prev_w is not None:
            out[t] = max(_mmd2(w, prev_w, gamma), 0.0)
        prev_w = w
    return out

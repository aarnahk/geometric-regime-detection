"""Mixed-state QFI via the SLD (Dingilian, Kurella et al., JCP 2026, Eqs. 8-12),
plus two baselines on the same rolling rho_t.

rho_t = (1/w) sum_s |psi(x_{t-s})><psi(x_{t-s})|; at w=1 SLD-QFI reduces to 4 g_aa.
"""

from __future__ import annotations

import numpy as np

from .embedding import error_hamiltonian


def _ground(x: np.ndarray, ops: np.ndarray) -> np.ndarray:
    _, evecs = np.linalg.eigh(error_hamiltonian(x, ops))
    return evecs[:, 0]


def window_density_matrix(states: np.ndarray, weights=None) -> np.ndarray:
    """rho = sum_s w_s |psi_s><psi_s| from ``(w, n)`` unit rows; uniform weights by default."""
    states = np.asarray(states)
    w, n = states.shape
    if weights is None:
        weights = np.full(w, 1.0 / w)
    else:
        weights = np.asarray(weights, dtype=float)
        weights = weights / weights.sum()
    rho = np.zeros((n, n), dtype=complex)
    for s in range(w):
        rho += weights[s] * np.outer(states[s], states[s].conj())
    return 0.5 * (rho + rho.conj().T)  # enforce Hermiticity against roundoff


def sld_operator(rho: np.ndarray, drho: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Symmetric logarithmic derivative L solving d_rho = (L rho + rho L)/2.

    Built in the eigenbasis of rho (JCP Eq. 10):

        L = sum_{k,k' : D_k + D_k' > tol} 2 <k|drho|k'> / (D_k + D_k') |k><k'|

    Pairs in the joint kernel of rho are excluded (they carry no information).
    """
    evals, U = np.linalg.eigh(rho)
    dr = U.conj().T @ drho @ U          # drho in the eigenbasis of rho
    denom = evals[:, None] + evals[None, :]
    mask = denom > tol
    L_eig = np.zeros_like(dr)
    L_eig[mask] = 2.0 * dr[mask] / denom[mask]
    L = U @ L_eig @ U.conj().T
    return 0.5 * (L + L.conj().T)


def sld_qfi(rho: np.ndarray, drho: np.ndarray, tol: float = 1e-12) -> float:
    """Quantum Fisher information F_Q = Tr(L^2 rho) (JCP Eq. 8)."""
    L = sld_operator(rho, drho, tol=tol)
    return float(np.real(np.trace(L @ L @ rho)))


def sld_qfi_feature(
    x: np.ndarray, ops: np.ndarray, a: int, eps: float = 1e-5
) -> float:
    """SLD-QFI of the pure state along feature a; must equal 4 g_aa (the pure-state test)."""
    xp = x.copy()
    xm = x.copy()
    xp[a] += eps
    xm[a] -= eps
    pp = _ground(xp, ops)
    pm = _ground(xm, ops)
    psi = _ground(x, ops)
    rho = np.outer(psi, psi.conj())
    drho = (np.outer(pp, pp.conj()) - np.outer(pm, pm.conj())) / (2 * eps)
    return sld_qfi(rho, drho)


def sld_qfi_time_series(
    X: np.ndarray, ops: np.ndarray, window: int = 20
) -> np.ndarray:
    """Tr(L^2 rho_t) with drho = rho_t - rho_{t-1}. NaN until ``window`` rows exist."""
    T, _ = X.shape
    states = np.stack([_ground(X[t], ops) for t in range(T)])

    out = np.full(T, np.nan)
    rho_prev = None
    for t in range(window - 1, T):
        rho_t = window_density_matrix(states[t - window + 1 : t + 1])
        if rho_prev is not None:
            drho = rho_t - rho_prev            # per-day change of the ensemble
            out[t] = sld_qfi(rho_t, drho)
        rho_prev = rho_t
    return out


def frobenius_rho_time_series(
    X: np.ndarray, ops: np.ndarray, window: int = 20
) -> np.ndarray:
    """||rho_t - rho_{t-1}||_F on SLD's rho_t: the naive-distance baseline."""
    T, _ = X.shape
    states = np.stack([_ground(X[t], ops) for t in range(T)])

    out = np.full(T, np.nan)
    rho_prev = None
    for t in range(window - 1, T):
        rho_t = window_density_matrix(states[t - window + 1 : t + 1])
        if rho_prev is not None:
            out[t] = float(np.linalg.norm(rho_t - rho_prev, ord="fro"))
        rho_prev = rho_t
    return out


def population_fisher_time_series(
    X: np.ndarray, ops: np.ndarray, window: int = 20
) -> np.ndarray:
    """Classical (population) part of SLD-QFI: eigenvalue changes only, no coherence term.

    Eigenvalues are matched day to day by eigenvector overlap, not rank (rank swaps on 3.5% of days).
    """
    from scipy.optimize import linear_sum_assignment

    T, _ = X.shape
    states = np.stack([_ground(X[t], ops) for t in range(T)])

    out = np.full(T, np.nan)
    prev_evals, prev_evecs = None, None
    for t in range(window - 1, T):
        rho_t = window_density_matrix(states[t - window + 1 : t + 1])
        evals, evecs = np.linalg.eigh(rho_t)
        order = np.argsort(evals)[::-1]
        evals, evecs = evals[order], evecs[:, order]
        if prev_evals is not None:
            overlap = np.abs(prev_evecs.conj().T @ evecs) ** 2
            _, col_ind = linear_sum_assignment(-overlap)  # maximize total overlap
            matched_cur = evals[col_ind]  # cur population matched to each prev population
            dp = matched_cur - prev_evals
            denom = matched_cur + prev_evals
            mask = denom > 1e-12
            out[t] = float(np.sum((2.0 * dp[mask]) ** 2 / denom[mask])) if mask.any() else 0.0
        prev_evals, prev_evecs = evals, evecs
    return out

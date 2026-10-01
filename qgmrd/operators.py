"""Fixed, seeded random Hermitian operators {A_k} (the paper's preferred heuristic, Sec. 2)."""

from __future__ import annotations

import numpy as np


def random_hermitian_operators(p: int, n: int, seed: int = 42) -> np.ndarray:
    """``(p, n, n)`` stack of A = (M + M^dagger)/2, M complex standard normal."""
    rng = np.random.default_rng(seed)
    ops = np.empty((p, n, n), dtype=complex)
    for k in range(p):
        M = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        ops[k] = (M + M.conj().T) / 2.0
    return ops

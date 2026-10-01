"""Classical baselines and harness controls.

``hmm_high_variance_prob`` : Gaussian HMM baseline (fit globally; causal version in scripts/causal_eval.py).
``realized_vol_series``    : primary control (vol crises).
``drawdown_series``        : second control (slow grinds); fails.
``trailing_return_series`` : third control (slow grinds); non-circular, works better.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM


def realized_vol_series(close: pd.Series, window: int = 20) -> pd.Series:
    """Rolling std of log returns. Positive control: validates the harness, not a channel.

    Preferred over the HMM: fits nothing, and HMM fits are unstable (2007: |d| 0.17 vs 2.20).
    Caveat: vol clusters, so its noise floor is high; compare tau across channels.
    """
    return np.log(pd.Series(close).astype(float)).diff().rolling(window).std()


def drawdown_series(close: pd.Series, window: int = 252) -> pd.Series:
    """``1 - price / trailing_peak``. Second control: stays high through slow declines.

    Caveats: persistent (high noise floor) and circular (windows were picked as
    declines). Check null floors, not raw |d|.
    """
    price = pd.Series(close).astype(float)
    peak = price.rolling(window, min_periods=1).max()
    return 1.0 - price / peak


def trailing_return_series(close: pd.Series, window: int = 20) -> pd.Series:
    """Negated ``window``-day log return. Third control: memory bounded by window, unlike drawdown."""
    log_price = np.log(pd.Series(close).astype(float))
    return -(log_price - log_price.shift(window))


def hmm_high_variance_prob(
    returns: np.ndarray, n_states: int = 2, seed: int = 42
) -> np.ndarray:
    """Posterior probability of the high-variance regime at each timestep."""
    r = np.asarray(returns, dtype=float).reshape(-1, 1)
    model = GaussianHMM(
        n_components=n_states,
        covariance_type="diag",
        n_iter=200,
        random_state=seed,
    )
    model.fit(r)
    variances = model.covars_.reshape(n_states)
    high = int(np.argmax(variances))
    return model.predict_proba(r)[:, high]

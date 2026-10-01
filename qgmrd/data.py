"""Data sources.

``synthetic_prices`` : two assets with an injected vol/corr crisis (offline smoke test).
``load_prices``      : pinned SPY/DIA snapshot loader; use this for real data.
``load_yfinance``    : raw fetch; don't call from analysis scripts (adjusted prices drift).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Pinned window for every README number; `end` is exclusive.
DATA_START = "2005-01-01"
DATA_END = "2026-07-01"
CACHE_PATH = Path(__file__).resolve().parent.parent / "data" / "spy_dia_close.csv"

# Multi-asset snapshot (Task 3), separate from SPY/DIA. Starts 2007-03 (UUP), so 14 crises.
MULTI_ASSET_TICKERS = ("SPY", "TLT", "UUP", "GLD")
MULTI_ASSET_CACHE_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "multi_asset_close.csv"
)


def synthetic_prices(
    T: int = 2000,
    crisis: tuple[int, int] = (1000, 1120),
    seed: int = 1,
) -> pd.DataFrame:
    """Two correlated assets with a crisis window of elevated vol and corr."""
    rng = np.random.default_rng(seed)
    base_vol, base_corr, base_drift = 0.008, 0.30, 0.0003
    crisis_vol, crisis_corr, crisis_drift = 0.030, 0.85, -0.0020

    rets = np.empty((T, 2))
    for t in range(T):
        in_crisis = crisis[0] <= t < crisis[1]
        vol = crisis_vol if in_crisis else base_vol
        corr = crisis_corr if in_crisis else base_corr
        drift = crisis_drift if in_crisis else base_drift
        cov = np.array(
            [[vol**2, corr * vol * vol], [corr * vol * vol, vol**2]]
        )
        rets[t] = rng.multivariate_normal([drift, drift], cov)

    prices = 100.0 * np.exp(np.cumsum(rets, axis=0))
    idx = pd.date_range("2015-01-01", periods=T, freq="B")
    return pd.DataFrame(prices, columns=["SPY", "DIA"], index=idx)


def crisis_mask(index: pd.DatetimeIndex, prices: pd.DataFrame,
                crisis: tuple[int, int] = (1000, 1120)) -> np.ndarray:
    """Boolean mask over ``index`` marking the synthetic crisis dates."""
    crisis_dates = prices.index[crisis[0] : crisis[1]]
    return index.isin(crisis_dates)


def load_yfinance(tickers=("SPY", "DIA"), start=DATA_START, end=DATA_END):
    """Raw close-price fetch. ``auto_adjust`` is explicit since yfinance's default has changed."""
    import yfinance as yf  # imported lazily; not needed for the synthetic demo

    data = yf.download(list(tickers), start=start, end=end,
                       auto_adjust=True, progress=False)
    close = data["Close"][list(tickers)].dropna()
    close.index.name = "Date"
    return close


def load_prices(tickers=("SPY", "DIA"), start=DATA_START, end=DATA_END,
                refresh=False):
    """Read the pinned snapshot at ``CACHE_PATH``, fetching once if missing.

    A snapshot, not just an end date, because adjusted closes rescale all history.
    ``refresh=True`` re-pulls it; every README number will then move.
    """
    tickers = list(tickers)
    if CACHE_PATH.exists() and not refresh:
        close = pd.read_csv(CACHE_PATH, index_col="Date", parse_dates=True)
        missing = [t for t in tickers if t not in close.columns]
        if missing:
            raise KeyError(f"{CACHE_PATH.name} lacks {missing}; "
                           f"re-run with refresh=True")
        close = close[tickers]
    else:
        close = load_yfinance(tickers, start=start, end=end)
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        close.to_csv(CACHE_PATH)

    return close.loc[(close.index >= pd.Timestamp(start))
                     & (close.index < pd.Timestamp(end))]


def load_multi_asset_prices(tickers=MULTI_ASSET_TICKERS, start=DATA_START,
                            end=DATA_END, refresh=False):
    """``load_prices`` for the multi-asset snapshot (Task 3); starts when every ticker exists."""
    tickers = list(tickers)
    if MULTI_ASSET_CACHE_PATH.exists() and not refresh:
        close = pd.read_csv(MULTI_ASSET_CACHE_PATH, index_col="Date", parse_dates=True)
        missing = [t for t in tickers if t not in close.columns]
        if missing:
            raise KeyError(f"{MULTI_ASSET_CACHE_PATH.name} lacks {missing}; "
                           f"re-run with refresh=True")
        close = close[tickers]
    else:
        close = load_yfinance(tickers, start=start, end=end)
        MULTI_ASSET_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        close.to_csv(MULTI_ASSET_CACHE_PATH)

    return close.loc[(close.index >= pd.Timestamp(start))
                     & (close.index < pd.Timestamp(end))]

"""Features: log returns, 5/20-day vol and momentum, plus a cross-asset term."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qgmrd.multiasset import (
    CORR_WINDOW,
    absorption_ratio_series,
    risk_aligned_mean_corr_series,
)


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    """11 features from a two-column price frame; rolling-window NaN rows dropped."""
    if prices.shape[1] != 2:
        raise ValueError("build_features expects exactly two price columns")

    logret = np.log(prices).diff()
    cols = list(prices.columns)
    feats: dict[str, pd.Series] = {}
    for c in cols:
        r = logret[c]
        feats[f"{c}_ret"] = r
        feats[f"{c}_vol5"] = r.rolling(5).std()
        feats[f"{c}_vol20"] = r.rolling(20).std()
        feats[f"{c}_mom5"] = r.rolling(5).mean()
        feats[f"{c}_mom20"] = r.rolling(20).mean()
    feats["xcorr20"] = logret[cols[0]].rolling(20).corr(logret[cols[1]])

    return pd.DataFrame(feats).dropna()


def build_features_multiasset(
    prices: pd.DataFrame, aggregate: str = "AR", corr_window: int = CORR_WINDOW
) -> pd.DataFrame:
    """Multi-asset features (Task 3): per-asset return and 20-day vol, plus one aggregate.

    Kept separate so SPY/DIA results are untouched. Curation fixed a priori.
    ``aggregate``: "AR" (absorption ratio, the pre-registered pick) or "MC" (mean pairwise corr).
    """
    if prices.shape[1] < 2:
        raise ValueError("build_features_multiasset expects at least two assets")

    logret = np.log(prices).diff()
    feats: dict[str, pd.Series] = {}
    for c in prices.columns:
        r = logret[c]
        feats[f"{c}_ret"] = r
        feats[f"{c}_vol20"] = r.rolling(20).std()

    if aggregate == "AR":
        feats["absorption_ratio"] = absorption_ratio_series(logret, corr_window)
    elif aggregate == "MC":
        feats["risk_aligned_mean_corr"] = risk_aligned_mean_corr_series(logret, corr_window)
    else:
        raise ValueError(f"unknown aggregate {aggregate!r}; use 'AR' or 'MC'")

    return pd.DataFrame(feats).dropna()

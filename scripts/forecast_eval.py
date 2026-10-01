"""Volatility forecasting test (FORECAST_PREREGISTRATION.md): does a channel beat HAR out of sample?

    python scripts/forecast_eval.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, normalize

from qgmrd.channels import (
    berry_phase_rate_series,
    ground_energy_series,
    qfi_logdet_series,
)
from qgmrd.classical_baseline import classical_bures_time_series, mmd_time_series
from qgmrd.data import load_prices
from qgmrd.embedding import ground_state
from qgmrd.features import build_features
from qgmrd.observables import reduced_purity, spectral_entropy
from qgmrd.operators import random_hermitian_operators
from qgmrd.sld import (
    frobenius_rho_time_series,
    population_fisher_time_series,
    sld_qfi_time_series,
)
from qgmrd.zscore import causal_zscore

N = 8
P = 8
DIM_A = 2
WIN = 20
SEED = 42
LEAD = 60                      # lead-in rows per yearly segment, embedded under the same fit
FIRST_FIT_END = 2007           # first embedding fit uses rows before 2007-01-01
OOS_START = "2010-01-01"
REFIT_EVERY = 22
PRIMARY_H = 22
HORIZONS = (22, 5)
FDR_ALPHA = 0.05
SUBPERIOD_SPLIT = "2018-01-01"

PRIMARY = ("spectral_entropy", "reduced_purity", "ground_energy_E0",
           "berry_phase_rate", "qfi_logdet", "sld_qfi_w20")
COMPARATORS = ("classical_bures_w20", "classical_mmd_w20",
               "frobenius_rho_w20", "classical_pop_fisher_w20")


# ---------------------------------------------------------------- channels

def segment_channels(Xp: np.ndarray, ops: np.ndarray) -> dict[str, np.ndarray]:
    """Raw channel series on one embedded segment (MMD is handled separately)."""
    T = Xp.shape[0]
    se = np.empty(T)
    rp = np.empty(T)
    for t in range(T):
        evals, psi = ground_state(Xp[t], ops)
        se[t] = spectral_entropy(evals)
        rp[t] = reduced_purity(psi, dim_a=DIM_A)
    return {
        "spectral_entropy": se,
        "reduced_purity": rp,
        "ground_energy_E0": ground_energy_series(Xp, ops),
        "berry_phase_rate": berry_phase_rate_series(Xp, ops),
        "qfi_logdet": qfi_logdet_series(Xp, ops),
        "sld_qfi_w20": sld_qfi_time_series(Xp, ops, window=WIN),
        "classical_bures_w20": classical_bures_time_series(Xp, window=WIN),
        "frobenius_rho_w20": frobenius_rho_time_series(Xp, ops, window=WIN),
        "classical_pop_fisher_w20": population_fisher_time_series(Xp, ops, window=WIN),
    }


def causal_channel_z(features: pd.DataFrame) -> dict[str, np.ndarray]:
    """Yearly-refit, sign-aligned embedding; raw channels stitched by year, then causal z-scored."""
    idx = features.index
    F = features.values
    T = len(idx)
    p = min(P, F.shape[1])
    ops = random_hermitian_operators(p, n=N, seed=SEED)
    raw = {k: np.full(T, np.nan) for k in PRIMARY + COMPARATORS}
    prev_comp = None

    for year in sorted(set(idx.year)):
        fit_end = pd.Timestamp(f"{max(year, FIRST_FIT_END)}-01-01")
        fit = idx < fit_end
        sc = StandardScaler().fit(F[fit])
        pc = PCA(n_components=p, random_state=SEED).fit(sc.transform(F[fit]))
        if prev_comp is not None:
            signs = np.sign(np.sum(pc.components_ * prev_comp, axis=1))
            signs[signs == 0] = 1.0
            pc.components_ *= signs[:, None]
        prev_comp = pc.components_.copy()

        rows = np.flatnonzero(idx.year == year)
        lo, hi = max(0, rows[0] - LEAD), rows[-1] + 1
        keep = rows - lo
        Xp = normalize(pc.transform(sc.transform(F[lo:hi])))
        for k, v in segment_channels(Xp, ops).items():
            raw[k][rows] = v[keep]

        # MMD bandwidth from fit rows only: embed rows [0, hi) and mask the fit rows.
        Xall = normalize(pc.transform(sc.transform(F[:hi])))
        mmd = mmd_time_series(Xall, window=WIN, causal_mask=fit[:hi])
        raw["classical_mmd_w20"][rows] = mmd[rows]
        print(f"  embedded {year}: fit rows < {fit_end.date()} ({int(fit.sum())})",
              flush=True)

    return {k: causal_zscore(v) for k, v in raw.items()}


# ---------------------------------------------------------------- forecasting

def har_frame(r: pd.Series) -> pd.DataFrame:
    """HAR regressors on daily squared returns, plus the leverage control term."""
    r2 = r ** 2
    return pd.DataFrame({
        "har_d": np.log(np.maximum(r2, 1e-8)),
        "har_w": np.log(r2.rolling(5).mean()),
        "har_m": np.log(r2.rolling(22).mean()),
        "leverage": np.minimum(r.rolling(5).sum(), 0.0),
    }, index=r.index)


def target(r: pd.Series, h: int) -> pd.Series:
    """log mean squared return over days t+1..t+h."""
    return np.log((r ** 2).rolling(h).mean().shift(-h))


def _ols_fit_predict(Xtr, ytr, Xte):
    A = np.column_stack([np.ones(len(Xtr)), Xtr])
    beta, *_ = np.linalg.lstsq(A, ytr, rcond=None)
    return np.column_stack([np.ones(len(Xte)), Xte]) @ beta


def oos_forecasts(Xbase: np.ndarray, Xaug: np.ndarray, y: np.ndarray,
                  idx: pd.DatetimeIndex, h: int) -> pd.DataFrame:
    """Expanding-window OLS refit every REFIT_EVERY origins; train row s needs s + h <= refit origin."""
    valid = np.isfinite(Xaug).all(axis=1) & np.isfinite(Xbase).all(axis=1) & np.isfinite(y)
    origins = np.flatnonzero(valid & (idx >= pd.Timestamp(OOS_START)))
    out = []
    for i in range(0, len(origins), REFIT_EVERY):
        block = origins[i:i + REFIT_EVERY]
        t_fit = block[0]
        train = np.flatnonzero(valid[: max(t_fit - h + 1, 0)])   # s + h <= t_fit
        fb = _ols_fit_predict(Xbase[train], y[train], Xbase[block])
        fa = _ols_fit_predict(Xaug[train], y[train], Xaug[block])
        out.append(pd.DataFrame({"y": y[block], "f_base": fb, "f_aug": fa},
                                index=idx[block]))
    return pd.concat(out)


def nw_mean_test(x: np.ndarray, lag: int) -> float:
    """Mean of x divided by its Newey-West (Bartlett) HAC standard error."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    u = x - x.mean()
    s = u @ u / n
    for l in range(1, lag + 1):
        s += 2.0 * (1.0 - l / (lag + 1)) * (u[l:] @ u[:-l]) / n
    return float(x.mean() / np.sqrt(s / n))


def clark_west(fc: pd.DataFrame, h: int) -> tuple[float, float]:
    """(R2_OOS, one-sided Clark-West p) for the nested augmented model vs. base."""
    eb = fc["y"] - fc["f_base"]
    ea = fc["y"] - fc["f_aug"]
    r2 = 1.0 - float((ea ** 2).mean() / (eb ** 2).mean())
    f = eb ** 2 - (ea ** 2 - (fc["f_base"] - fc["f_aug"]) ** 2)
    stat = nw_mean_test(f.values, lag=h)
    return r2, float(1.0 - norm.cdf(stat))


def bh_fdr(pvals: list[float]) -> np.ndarray:
    """Benjamini-Hochberg q-values (monotone-enforced)."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


def insample_t(y: np.ndarray, X: np.ndarray, h: int) -> float:
    """Full-period Newey-West t-stat of the last regressor's coefficient (descriptive only)."""
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    A = np.column_stack([np.ones(ok.sum()), X[ok]])
    beta, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
    e = y[ok] - A @ beta
    n = len(e)
    S = (A * e[:, None]).T @ (A * e[:, None]) / n
    for l in range(1, h + 1):
        G = (A[l:] * e[l:, None]).T @ (A[:-l] * e[:-l, None]) / n
        S += (1.0 - l / (h + 1)) * (G + G.T)
    Q = np.linalg.inv(A.T @ A / n)
    V = Q @ S @ Q / n
    return float(beta[-1] / np.sqrt(V[-1, -1]))


# ---------------------------------------------------------------- main

def run_horizon(h, har, z, idx):
    y = target(har["_r"], h).values
    base_cols = ["har_d", "har_w", "har_m"]
    Xbase = har[base_cols].values
    res = {}
    names = ("leverage",) + PRIMARY + COMPARATORS
    for name in names:
        extra = har["leverage"].values if name == "leverage" else z[name]
        Xaug = np.column_stack([Xbase, extra])
        fc = oos_forecasts(Xbase, Xaug, y, idx, h)
        r2, p = clark_west(fc, h)
        early = fc.index < pd.Timestamp(SUBPERIOD_SPLIT)
        r2a, pa = clark_west(fc[early], h)
        r2b, pb = clark_west(fc[~early], h)
        row = {"r2": r2, "p": p, "r2_early": r2a, "p_early": pa,
               "r2_late": r2b, "p_late": pb, "n": len(fc),
               "t_in": insample_t(y, Xaug, h), "fc": fc}
        if name != "leverage":
            Xlev = np.column_stack([Xbase, har["leverage"].values])
            fcl = oos_forecasts(Xlev, np.column_stack([Xlev, extra]), y, idx, h)
            row["r2_vs_lev"], row["p_vs_lev"] = clark_west(fcl, h)
        res[name] = row
    return res


def print_table(res, names, q=None):
    print(f"{'channel':<26}{'R2_oos':>9}{'CW p':>9}{'q':>8}{'early R2':>10}{'late R2':>9}"
          f"{'vs lev R2':>11}{'p':>8}{'t_in':>7}{'n':>6}")
    for i, name in enumerate(names):
        r = res[name]
        qs = f"{q[i]:.3f}" if q is not None else "-"
        vl = (f"{r['r2_vs_lev']:>+11.4f}{r['p_vs_lev']:>8.3f}" if "r2_vs_lev" in r
              else f"{'-':>11}{'-':>8}")
        print(f"{name:<26}{r['r2']:>+9.4f}{r['p']:>9.3f}{qs:>8}{r['r2_early']:>+10.4f}"
              f"{r['r2_late']:>+9.4f}{vl}{r['t_in']:>7.2f}{r['n']:>6}")


def main() -> None:
    prices = load_prices(("SPY", "DIA"))
    features = build_features(prices)
    idx = features.index
    r = np.log(prices["SPY"]).diff()
    har = har_frame(r).reindex(idx)
    har["_r"] = r.reindex(idx)
    print("Building causal channel series (yearly refits):")
    z = causal_channel_z(features)

    for h in HORIZONS:
        res = run_horizon(h, har, z, idx)
        tag = "PRIMARY" if h == PRIMARY_H else "SECONDARY"
        print("\n" + "=" * 96)
        print(f"h = {h} ({tag}): HAR + x vs HAR, expanding-window OOS from {OOS_START}")
        print("=" * 96)
        lev = res["leverage"]
        gate = lev["p"] < FDR_ALPHA
        print(f"POSITIVE CONTROL leverage: R2_oos = {lev['r2']:+.4f}, CW p = {lev['p']:.4f}"
              f"  -> {'PASSES' if gate else 'FAILS'}"
              + ("" if h == PRIMARY_H else " (secondary horizon, not a gate)"))
        print("\nPrimary family" + (" (BH-FDR):" if h == PRIMARY_H else " (no decision at this h):"))
        q = bh_fdr([res[c]["p"] for c in PRIMARY])
        print_table(res, PRIMARY, q)
        print("\nComparators (outside the family):")
        print_table(res, COMPARATORS)

        if h == PRIMARY_H:
            print("\nDECISION (h = 22):")
            if not gate:
                print("  VOID: positive control fails, harness underpowered; no channel verdict.")
            else:
                passed = [c for i, c in enumerate(PRIMARY)
                          if q[i] < FDR_ALPHA and res[c]["r2"] > 0]
                print(f"  channels passing (q < {FDR_ALPHA} and R2_oos > 0): "
                      f"{passed if passed else 'none'}")
                if "sld_qfi_w20" in passed:
                    a = res["sld_qfi_w20"]["fc"]
                    b = res["classical_pop_fisher_w20"]["fc"].reindex(a.index)
                    d = (a["y"] - a["f_aug"]) ** 2 - (b["y"] - b["f_aug"]) ** 2
                    ok = d.notna()
                    stat = nw_mean_test(d[ok].values, lag=h)
                    print(f"  SLD vs pop-Fisher (DM, two-sided): "
                          f"p = {2 * (1 - norm.cdf(abs(stat))):.3f}, "
                          f"{'SLD lower loss' if stat < 0 else 'pop-Fisher lower loss'}")
    print()


if __name__ == "__main__":
    main()

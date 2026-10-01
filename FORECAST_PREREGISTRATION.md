# Pre-registration: volatility forecasting with geometric channels

**Status: pre-registration. Recorded BEFORE any forecasting result is computed.**
It is committed on its own, before `scripts/forecast_eval.py` exists, so the
commit order is the proof. Nothing below is revised in response to results; a
knob that must change is a new pre-registration with the reason recorded.

Naming: this is an **expanding-window out-of-sample forecast with periodic
refits**. It is not called walk-forward; that term stays reserved for the
roadmap's monthly-refit detection protocol.

## 1. Why this test, and what it can and cannot say

The crisis panel tops out at 15 events, so even the realized-vol control cannot
reach the 5 needed to pass FDR. This test swaps the event count for a target that
exists every day: **how volatile will SPY be over the next month?** About 4,000
out-of-sample forecast days replace 15 crisis windows.

The question per channel: **does adding today's channel value to a standard
volatility forecast make the forecast more accurate, out of sample?**

This is a new claim. The project so far makes only contemporaneous detection
claims; a pass here is a forecasting claim and must be reported as such. A fail
here says nothing about detection.

The bar is deliberately hard. The 11 input features already contain `vol5` and
`vol20`, so a channel that only re-encodes recent volatility will add nothing over
the benchmark, which is built from recent volatility. **Expected outcome: null for
most or all channels.** That expectation is recorded here so a null is not read as
a surprise and a pass is not read as confirmation of a prior.

## 2. Data

- `data/spy_dia_close.csv`, the pinned snapshot, 2005-01-01 to 2026-07-01 (exclusive).
- `r_t` = SPY daily log return.
- Features: `build_features` (the same 11 SPY/DIA features as the panel).

## 3. Target

`y_t(h) = log( (1/h) * sum_{i=1..h} r_{t+i}^2 )`: log mean squared return over the
next `h` trading days. **Primary: h = 22.** Secondary: h = 5.

## 4. Models

All models are OLS on the log scale.

- **HAR (benchmark).** Regressors: `log max(r_t^2, 1e-8)`, `log mean(r^2 over last 5)`,
  `log mean(r^2 over last 22)`. Daily-return analog of Corsi's HAR-RV.
- **HAR + channel.** HAR plus one channel's causal z-score (Algorithm 1, `w = 20`,
  `m = 60`, the same transform as every panel result). One channel at a time.
- **HAR + leverage (positive control).** HAR plus `min(sum_{i=0..4} r_{t-i}, 0)`.
  The leverage effect (falling prices raise future volatility) is long established
  for equity indices, so this term should beat HAR. It validates that the harness
  can detect a real incremental predictor.

## 5. Channels

**Primary family (6, the only tests in the FDR decision):** `spectral_entropy`,
`reduced_purity`, `ground_energy_E0`, `berry_phase_rate`, `qfi_logdet`, `sld_qfi_w20`.

**Comparators (reported, outside the family):** `classical_bures_w20`,
`classical_mmd_w20`, `frobenius_rho_w20`, `classical_pop_fisher_w20`.

**Excluded:** the Gaussian HMM. `predict_proba` returns smoothed posteriors, which
use later days within the scored block; that would be a look-ahead leak in a
forecasting test.

## 6. Causal construction of the channel series

- The embedding (StandardScaler + PCA, `p = 8`, `n = 8`, seed 42, same random
  operators) is **refit once per calendar year**. Year `Y` is embedded with a fit on
  all feature rows dated before 1 January of `Y`. The first fit uses rows before
  2007-01-01 and embeds 2005 to 2007. Those early rows serve only as regression
  training data and are never forecast targets.
- **PCA sign alignment:** each refit's components are sign-flipped to have a
  positive dot product with the previous fit's matching component. `H(x)` is not
  sign-invariant, so unaligned flips would inject artificial jumps.
- Each year is embedded with a 60-row lead-in under the same fit, so SLD's 20-day
  window and the Berry difference never mix two fits. Only year `Y`'s rows are kept.
  The yearly pieces are stitched together, and the causal z-score runs over the
  stitched series.
- MMD's bandwidth is calibrated on that year's fit rows only.

Accepted cost: raw channel values can step at year boundaries. The causal z-score
and the regression's own refits absorb part of this. It is noted, not tuned.

## 7. Out-of-sample protocol

- Forecast origins: every trading day `t` from the first trading day of 2010
  through the last day with a fully observed `h`-day target.
- Regressions are re-estimated every 22 trading days on an expanding window. A
  training row `s` is used only if `s + h <= t_fit`, so its target is fully known at
  the refit date. Without this rule, overlapping targets leak the future.
- HAR, HAR + channel, and HAR + leverage use **the same rows**: those where every
  regressor is non-NaN for that channel.

## 8. Loss, test, and decision rule

- Loss: squared error of the log-variance forecast.
- `R²_OOS = 1 - MSE(augmented) / MSE(HAR)`.
- Test: **Clark-West (2007)** MSPE-adjusted statistic. The models are nested, so
  Diebold-Mariano would be biased toward the smaller model. Newey-West HAC
  variance with lag `h` (overlapping targets). One-sided.
- **Control gate:** HAR + leverage must reach p < 0.05 at h = 22. If it does not,
  the run is **VOID** (underpowered harness), not a null. This is the same
  discipline the panel applied to realized vol.
- **Channel pass:** BH-FDR across the 6 primary channels at h = 22, α = 0.05. A
  channel passes if q < 0.05 **and** `R²_OOS > 0`.

## 9. Secondary, reported but not decision-bearing

- h = 5.
- Each channel against HAR + leverage (is it more than the leverage effect?).
- Subperiods 2010 to 2017 and 2018 onward.
- The four comparators against HAR. If `sld_qfi_w20` passes, compare it with
  `classical_pop_fisher_w20` (the same `rho_t` without the coherence term); that
  is the SLD question restated for forecasting.
- In-sample full-period Newey-West t-statistics, as description only.

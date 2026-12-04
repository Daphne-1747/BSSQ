#!/usr/bin/env python3
"""
evaluation.py  (simplified version)
===================================
VaR evaluation shared by ALL models (HS, GARCH(1,1)-t, HAR-QR, MLP-QR, LSTM-QR).

Three evaluation dimensions only:
  * Loss value            : mean pinball loss (+ relative loss reduction vs a benchmark)
  * Unconditional coverage: expected / actual violations, failure rate, Kupiec UC
  * Conditional coverage  : Christoffersen CC  (IND is computed in the background to explain a CC rejection)

The extended version (DQ, exact binomial, Diebold-Mariano + Newey-West, Holm) is archived in
evaluation_extended.py and is NOT part of the formal pipeline.

Conventions
-----------
* y : realised returns r_{t+1};  q : VaR forecast for the same day (alpha-quantile, negative for left tail).
* A violation ("hit") is  y < q  (strict).
* Forecasts and returns should be pandas Series with a DatetimeIndex.  If both inputs are Series their
  dates must be identical, unique and increasing - otherwise an error is raised (no silent misalignment).
* NaN / Inf are never tolerated: a failed model estimate must be handled (and logged) by the model code,
  not silently counted as "no violation".
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy

# ------------------------------------------------------------------ pre-specified study design
OOS_START, OOS_END, OOS_N = "2008-02-05", "2018-06-27", 2618      # ONE common out-of-sample period
WINDOWS = (500, 1000, 1500, 2000)                                  # rolling-window lengths
MAIN_WINDOW = 1000                                                 # pre-specified main specification
ALPHAS = (0.01, 0.05, 0.10)
PERIODS = {"GFC-related stress": ("2008-02-05", "2009-12-31"),
           "Post-GFC": ("2010-01-01", "2018-06-27")}


# ------------------------------------------------------------------ input safety
def validate_inputs(y, q, alpha):
    """Validate returns / VaR forecasts / alpha and return float numpy arrays.

    Raises ValueError on: mixed Series/array inputs, non-datetime or duplicated or unsorted dates,
    misaligned dates, wrong dimension or length mismatch, fewer than 2 observations,
    NaN/Inf in returns or forecasts, alpha outside (0, 1).
    """
    y_ser, q_ser = isinstance(y, pd.Series), isinstance(q, pd.Series)
    if y_ser != q_ser:
        raise ValueError("Returns and forecasts must both be pandas Series (dated) or both arrays.")
    if y_ser:
        for name, s in (("returns", y), ("forecasts", q)):
            if not isinstance(s.index, pd.DatetimeIndex):
                raise ValueError(f"{name} must have a DatetimeIndex.")
            if s.index.hasnans or not s.index.is_unique:
                raise ValueError(f"{name} contain duplicated dates.")
            if not s.index.is_monotonic_increasing:
                raise ValueError(f"{name} dates are not in increasing order.")
        if not y.index.equals(q.index):
            raise ValueError("Forecast dates are not aligned with the return dates.")
    ya, qa = np.asarray(y, dtype=float), np.asarray(q, dtype=float)
    if ya.ndim != 1 or qa.ndim != 1:
        raise ValueError("Inputs must be 1-dimensional.")
    if ya.shape != qa.shape:
        raise ValueError("Forecast and target lengths differ.")
    if len(ya) < 2:
        raise ValueError("Insufficient observations.")
    if not np.isfinite(ya).all():
        raise ValueError("Invalid realised returns (NaN/Inf).")
    if not np.isfinite(qa).all():
        raise ValueError("Invalid VaR forecasts (NaN/Inf): handle failed estimates explicitly.")
    if not 0 < alpha < 1:
        raise ValueError("Invalid quantile level.")
    return ya, qa


def check_design(index, expected_index):
    """Compare all dates against the authoritative index derived from raw SPY data."""
    index, expected_index = pd.DatetimeIndex(index), pd.DatetimeIndex(expected_index)
    if (index.hasnans or expected_index.hasnans or not index.is_unique
            or not expected_index.is_unique or not index.is_monotonic_increasing
            or not expected_index.is_monotonic_increasing or len(index) == 0
            or not index.equals(expected_index)):
        raise ValueError("Forecast dates differ from the common OOS dates.")


# ------------------------------------------------------------------ basics
def pinball_loss(y, q, alpha):
    """Per-observation pinball loss  rho_alpha(y - q) = (alpha - 1{y<q}) (y - q)  >= 0."""
    u = np.asarray(y, float) - np.asarray(q, float)
    return np.maximum(alpha * u, (alpha - 1.0) * u)


def hits(y, q):
    """Violation indicator 1{y < q}; refuses NaN/Inf instead of silently returning 0."""
    y, q = np.asarray(y, float), np.asarray(q, float)
    if not (np.isfinite(y).all() and np.isfinite(q).all()):
        raise ValueError("NaN/Inf in returns or forecasts.")
    return (y < q).astype(int)


def relative_loss_reduction(loss, loss_benchmark):
    """1 - L_model / L_benchmark  (positive = model has lower mean pinball loss). A descriptive
    measure of improvement size, not a significance test."""
    loss, base = np.asarray(loss, float), np.asarray(loss_benchmark, float)
    if not (np.isfinite(loss).all() and np.isfinite(base).all()) or np.any(base <= 0):
        raise ValueError("Invalid model or benchmark loss.")
    return 1.0 - loss / base


# ------------------------------------------------------------------ Kupiec UC
def kupiec_uc(h, alpha):
    """Kupiec (1995) unconditional-coverage LR test, chi2(1)."""
    h = np.asarray(h).astype(int)
    n, x = len(h), int(h.sum())
    ph = x / n
    ll0 = xlogy(n - x, 1 - alpha) + xlogy(x, alpha)
    ll1 = xlogy(n - x, 1 - ph) + xlogy(x, ph)          # xlogy handles 0*log(0)
    lr = max(-2 * (ll0 - ll1), 0.0)
    return {"LR_uc": lr, "p_uc": stats.chi2.sf(lr, 1)}


# ------------------------------------------------------------------ Christoffersen
def christoffersen(h, alpha):
    """Christoffersen (1998) IND (chi2(1)) and CC (chi2(2)) tests.

    Both use the same first-order Markov likelihood on the n-1 transitions, hence
        LR_cc = LR_uc' + LR_ind ,   LR_uc' = Kupiec statistic computed on h[1:].
    IND is kept in the background to explain a CC rejection; the main table shows CC only.
    """
    h = np.asarray(h).astype(int)
    a, b = h[:-1], h[1:]
    n00 = int(((a == 0) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    n11 = int(((a == 1) & (b == 1)).sum())
    pi01 = n01 / max(n00 + n01, 1)
    pi11 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    ll_alpha = xlogy(n00 + n10, 1 - alpha) + xlogy(n01 + n11, alpha)
    ll_pi = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    ll_mk = xlogy(n00, 1 - pi01) + xlogy(n01, pi01) + xlogy(n10, 1 - pi11) + xlogy(n11, pi11)
    lr_ind = max(-2 * (ll_pi - ll_mk), 0.0)
    lr_cc = max(-2 * (ll_alpha - ll_mk), 0.0)
    return {"LR_ind": lr_ind, "p_ind": stats.chi2.sf(lr_ind, 1),
            "LR_cc": lr_cc, "p_cc": stats.chi2.sf(lr_cc, 2),
            "P(hit|prev hit)": pi11 if (n10 + n11) > 0 else np.nan}


# ------------------------------------------------------------------ one model / one alpha
def backtest(y, q, alpha):
    """Loss + UC + CC (+ IND in the background) for one model, one alpha, one sample."""
    y, q = validate_inputs(y, q, alpha)
    h = hits(y, q)
    out = {"N": len(h), "alpha": alpha, "hits": int(h.sum()), "expected": alpha * len(h),
           "rate": h.mean(), "mean_pinball": pinball_loss(y, q, alpha).mean()}
    out.update(kupiec_uc(h, alpha))
    out.update(christoffersen(h, alpha))
    return out


# ------------------------------------------------------------------ many models / periods
def backtest_table(y, qdict, alphas=ALPHAS, periods=None, enforce_design=False, expected_index=None):
    """Full backtest table (index: period, model, alpha).

    y      : pd.Series of realised returns with DatetimeIndex.
    qdict  : {(model, alpha): pd.Series of VaR forecasts}; every series must carry exactly y's dates.
    periods: optional {label: (start, end)} sub-samples, e.g. PERIODS (GFC-related stress / Post-GFC).
             Formal tests in the ~482-day stress period have little power at 1% (4.8 expected hits).
    enforce_design: require y.index to equal the pre-specified common OOS period.
    """
    if not isinstance(y, pd.Series):
        raise ValueError("y must be a pandas Series with a DatetimeIndex.")
    if enforce_design:
        if expected_index is None:
            raise ValueError("Supply expected_index from the raw dataset.")
        check_design(y.index, expected_index)
    models = sorted({m for m, _ in qdict})
    for mdl in models:
        for a in alphas:
            if (mdl, a) not in qdict:
                raise ValueError(f"Missing forecasts for model {mdl!r}, alpha={a}.")
    spans = {"full": (None, None)}
    if periods:
        spans.update(periods)
    rows = []
    for lab, (s, e) in spans.items():
        ys = y if s is None else y.loc[s:e]
        for mdl in models:
            for a in alphas:
                q = qdict[(mdl, a)]
                qs = q if s is None else q.loc[s:e]
                r = backtest(ys, qs, a)       # validates dates, NaN, alpha on every call
                r.update({"period": lab, "model": mdl})
                rows.append(r)
    return pd.DataFrame(rows).set_index(["period", "model", "alpha"])


def main_table(bt, benchmark=None):
    """Compact results table: Hits / Expected / FailureRate / Loss / UC p / CC p
    (+ relative loss reduction vs `benchmark` model when given)."""
    t = bt[["hits", "expected", "rate", "mean_pinball", "p_uc", "p_cc"]].copy()
    t.columns = ["Hits", "Expected", "FailureRate", "Loss", "UC_p", "CC_p"]
    if benchmark is not None:
        base = t["Loss"].xs(benchmark, level="model")
        key = pd.MultiIndex.from_arrays([t.index.get_level_values("period"),
                                         t.index.get_level_values("alpha")])
        t[f"RelLossRed_vs_{benchmark}"] = relative_loss_reduction(t["Loss"].values, base.reindex(key).values)
    return t

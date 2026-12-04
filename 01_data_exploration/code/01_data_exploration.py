#!/usr/bin/env python3
"""
01_data_exploration.py
=======================
Data exploration for the SPY one-day-ahead VaR forecasting project.

Dependencies: numpy, pandas, scipy, matplotlib, seaborn (no statsmodels/arch needed;
all diagnostics - ACF, Ljung-Box, ARCH-LM, ADF, GPH, Hill, Kupiec, Christoffersen,
Newey-West OLS - are implemented here so they can be reused in later scripts).

Usage:
    python 01_data_exploration.py --data spy_data.csv --out exploration_output

Outputs (under --out):
    exploration_log.txt     full printed log with every number quoted in the report
    tables/*.csv            summary tables
    figures/*.png           figures
    features.csv            leakage-safe candidate features (row t uses info up to t,
                            y_next = r_{t+1} is the forecasting target).
                            Main HAR volatility predictors: sv_d, sv_w, sv_m
                            (sv_w / sv_m = 5 / 22-day averages of DAILY sqrt(rv5)).

Convention used everywhere: a feature in row t is known at the close of day t and
is used to forecast r_{t+1}.
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.special import xlogy

# --------------------------------------------------------------------------- setup
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="spy_data.csv")
ap.add_argument("--out", default="exploration_output")
args = ap.parse_args()

FIG = os.path.join(args.out, "figures")
TAB = os.path.join(args.out, "tables")
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)
LOG = open(os.path.join(args.out, "exploration_log.txt"), "w")

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False})
ALPHAS = [0.01, 0.05, 0.10]


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.write(s + "\n")


def section(t):
    say("\n" + "=" * 80 + "\n" + t + "\n" + "=" * 80)


def save_table(df, name, **kw):
    df.to_csv(os.path.join(TAB, name + ".csv"), **kw)


def save_fig(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name + ".png"), bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ test utilities
def acf(x, nlags):
    x = np.asarray(x, float)
    x = x - x.mean()
    d = (x * x).sum()
    return np.array([1.0] + [(x[:-k] * x[k:]).sum() / d for k in range(1, nlags + 1)])


def ljung_box(x, lags):
    n = len(x)
    a = acf(x, lags)[1:]
    q = n * (n + 2) * np.sum(a ** 2 / (n - np.arange(1, lags + 1)))
    return q, stats.chi2.sf(q, lags)


def arch_lm(r, lags=5):
    e2 = (np.asarray(r) - np.mean(r)) ** 2
    y = e2[lags:]
    X = np.column_stack([np.ones(len(y))] + [e2[lags - k:-k] for k in range(1, lags + 1)])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ b
    r2 = 1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum()
    lm = len(y) * r2
    return lm, stats.chi2.sf(lm, lags)


def adf(x, maxlag=20):
    """ADF with constant; lag chosen by AIC on a common sample. Asymptotic crit. values:
    1% -3.43, 5% -2.86, 10% -2.57."""
    x = np.asarray(x, float)
    dx = np.diff(x)
    y = dx[maxlag:]
    best = None
    for L in range(maxlag + 1):
        cols = [np.ones(len(y)), x[maxlag:len(x) - 1]]
        for j in range(1, L + 1):
            cols.append(dx[maxlag - j:len(dx) - j])
        X = np.column_stack(cols)
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        e = y - X @ b
        n, k = X.shape
        aic = n * np.log((e ** 2).sum() / n) + 2 * k
        if best is None or aic < best[0]:
            s2 = (e ** 2).sum() / (n - k)
            se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
            best = (aic, b[1] / se, L)
    return best[1], best[2]


def gph(x, power=0.55):
    """Geweke-Porter-Hudak log-periodogram estimate of the fractional integration order d."""
    x = np.asarray(x, float)
    x = x - x.mean()
    n = len(x)
    m = int(n ** power)
    f = np.fft.fft(x)
    I = (np.abs(f[1:m + 1]) ** 2) / (2 * np.pi * n)
    lam = 2 * np.pi * np.arange(1, m + 1) / n
    reg = -np.log(4 * np.sin(lam / 2) ** 2)
    X = np.column_stack([np.ones(m), reg])
    b = np.linalg.lstsq(X, np.log(I), rcond=None)[0]
    return b[1], np.pi / np.sqrt(24 * m)


def hill(losses, k):
    s = np.sort(np.asarray(losses))[::-1]
    return 1.0 / np.mean(np.log(s[:k] / s[k]))


def kupiec(hits, a):
    hits = np.asarray(hits).astype(int)
    n, x = len(hits), hits.sum()
    ph = x / n
    ll0 = xlogy(n - x, 1 - a) + xlogy(x, a)
    ll1 = xlogy(n - x, 1 - ph) + xlogy(x, ph)
    lr = max(-2 * (ll0 - ll1), 0.0)
    return lr, stats.chi2.sf(lr, 1)


def christoffersen_ind(hits):
    h = np.asarray(hits).astype(int)
    a, b = h[:-1], h[1:]
    n00 = ((a == 0) & (b == 0)).sum()
    n01 = ((a == 0) & (b == 1)).sum()
    n10 = ((a == 1) & (b == 0)).sum()
    n11 = ((a == 1) & (b == 1)).sum()
    pi01 = n01 / max(n00 + n01, 1)
    pi11 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    ll0 = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    ll1 = (xlogy(n00, 1 - pi01) + xlogy(n01, pi01)
           + xlogy(n10, 1 - pi11) + xlogy(n11, pi11))
    lr = max(-2 * (ll0 - ll1), 0.0)
    return lr, stats.chi2.sf(lr, 1)


def kupiec_power(N, a, p1):
    """Exact power of the 5% Kupiec test with N forecasts if the true violation rate is p1."""
    x = np.arange(N + 1)
    ph = x / N
    ll0 = xlogy(N - x, 1 - a) + xlogy(x, a)
    ll1 = xlogy(N - x, 1 - ph) + xlogy(x, ph)
    lr = -2 * (ll0 - ll1)
    rej = lr > stats.chi2.ppf(0.95, 1)
    return stats.binom.pmf(x, N, p1)[rej].sum()


def ols_nw(y, X, L=10):
    """OLS with Newey-West (HAC) standard errors. Returns coef, t-stats, R2."""
    y = np.asarray(y, float)
    X = np.column_stack([np.ones(len(X)), np.asarray(X, float)])
    n = len(y)
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    e = y - X @ b
    Xe = X * e[:, None]
    S = Xe.T @ Xe / n
    for l in range(1, L + 1):
        w = 1 - l / (L + 1)
        G = Xe[l:].T @ Xe[:-l] / n
        S += w * (G + G.T)
    V = n * XtXi @ S @ XtXi
    r2 = 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return b, b / np.sqrt(np.diag(V)), r2


def desc(x):
    x = pd.Series(x).dropna()
    return {"n": len(x), "mean": x.mean(), "std": x.std(), "skew": stats.skew(x),
            "ex_kurt": stats.kurtosis(x), "min": x.min(), "q01": x.quantile(.01),
            "q05": x.quantile(.05), "q10": x.quantile(.10), "median": x.median(),
            "q90": x.quantile(.90), "q95": x.quantile(.95), "q99": x.quantile(.99),
            "max": x.max()}


# =========================================================================== 1. DATA
section("1. DATA STRUCTURE AND QUALITY")
df = pd.read_csv(args.data, index_col=0, parse_dates=True)
df.index.name = "date"
r, rv, bv = df["log_ret"], df["rv5"], df["bv"]
n = len(df)

say("VARIABLE SPECIFICATION (Oxford-Man Realized Library convention, 5-minute returns r_{t,j}):\n"
    "  log_ret : r_t   = log(P_t / P_{t-1})                (forecasting target r_{t+1})\n"
    "  rv5     : RV5_t = sum_{j=1..M} r_{t,j}^2            (realised variance)\n"
    "  bv      : BV_t  = (pi/2) sum_{j=2..M} |r_{t,j}||r_{t,j-1}|   (bipower variation)\n"
    "  The README names rv5 'realized volatility' without giving units; the magnitudes below are\n"
    "  consistent with VARIANCE units, so volatility is obtained as sqrt(rv5).\n")
say(f"Rows: {n}   Columns: {list(df.columns)}")
say(f"Period: {df.index.min().date()} -> {df.index.max().date()}  "
    f"({(df.index.max() - df.index.min()).days / 365.25:.2f} years)")
say(f"Missing values per column: {df.isna().sum().to_dict()}")
say(f"Duplicated dates: {df.index.duplicated().sum()}   "
    f"Index monotonic increasing: {df.index.is_monotonic_increasing}")
gaps = df.index.to_series().diff().dt.days
prev = df.index.to_series().shift(1)
say("Calendar gaps > 4 days (a normal weekend + one holiday is at most 4):")
for dt_, g_ in gaps[gaps > 4].items():
    say(f"    {prev[dt_].date()} -> {dt_.date()}  ({int(g_)} days)")
say("  (2001-09: 9/11 closure; 2007-01-02: Ford funeral closure; 2012-10-29/30: Hurricane Sandy. "
    "2003-01-17/21 and 2004-01-12/13 look like missing trading days - about 4 of 4,644, immaterial.)")
per_year = df.groupby(df.index.year).size()
say(f"Observations per year: min={per_year.min()} ({per_year.idxmin()}), "
    f"max={per_year.max()} ({per_year.idxmax()})  [2000 and 2018 are partial/full-year check]")
say(f"Non-positive rv5: {(rv <= 0).sum()}   non-positive bv: {(bv <= 0).sum()}   "
    f"exact-zero returns: {(r == 0).sum()}")
say(f"Largest |return|: {r.abs().max():.4f} on {r.abs().idxmax().date()}")
say(f"Largest rv5: {rv.max():.6f} on {rv.idxmax().date()}  "
    f"(sqrt -> daily vol {np.sqrt(rv.max()):.4f})")
say("Unit check: magnitudes are consistent with VARIANCE units (sqrt(mean rv5) = "
    f"{np.sqrt(rv.mean()):.4f} vs std(r) = {r.std():.4f}); volatility = sqrt(rv5).")

t1 = pd.DataFrame({c: desc(df[c]) for c in df.columns}).T
save_table(t1, "01_descriptive_stats")
say("\nDescriptive statistics:\n" + t1[["mean", "std", "skew", "ex_kurt", "min", "median", "max"]]
    .to_string(float_format=lambda v: f"{v:.6g}"))

# Table-1 style summary (kurtosis is NON-excess, i.e. normal = 3)
def table1_row(x, scale=1.0):
    x = pd.Series(x).dropna()
    return {"N": len(x), "Mean": x.mean() * scale, "Median": x.median() * scale, "Max": x.max() * scale,
            "Min": x.min() * scale, "S.D.": x.std() * scale, "Skewness": stats.skew(x),
            "Kurtosis": stats.kurtosis(x) + 3}
tbl1 = pd.DataFrame({"log_ret (%)": table1_row(r, 100), "rv5 (x1e-4)": table1_row(rv, 1e4),
                     "bv (x1e-4)": table1_row(bv, 1e4)}).T
say("\nTable-1 style summary (kurtosis non-excess):\n" + tbl1.to_string(float_format=lambda v: f"{v:.3f}"))
save_table(tbl1, "01_table1_style")

# Figure 1: overview
fig, ax = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
ax[0].plot(df.index, np.exp(r.cumsum()), lw=0.9, color="C0")
ax[0].set_ylabel("Cumulative growth (start=1)")
ax[0].set_title("SPY: cumulative return, daily log-returns, annualised realised volatility")
ax[1].plot(df.index, r, lw=0.5, color="C1")
ax[1].set_ylabel("log_ret")
ax[2].semilogy(df.index, np.sqrt(rv * 252), lw=0.6, color="C3", label="sqrt(252*rv5)")
ax[2].semilogy(df.index, np.sqrt(bv * 252), lw=0.6, color="C2", alpha=0.6, label="sqrt(252*bv)")
ax[2].set_ylabel("Annualised vol (log scale)")
ax[2].legend(loc="upper right")
save_fig(fig, "fig01_overview")

# ============================================================= 2. RETURN DISTRIBUTION
section("2. UNCONDITIONAL DISTRIBUTION OF RETURNS")
d = desc(r)
say(f"mean={d['mean']:.6f} std={d['std']:.5f} annualised vol={d['std'] * np.sqrt(252):.2%}")
say(f"skewness={d['skew']:.3f}  excess kurtosis={d['ex_kurt']:.3f}")
jb = stats.jarque_bera(r)
say(f"Jarque-Bera = {jb.statistic:.1f}, p = {jb.pvalue:.3g}  -> normality rejected")
df_t, loc_t, sc_t = stats.t.fit(r)
say(f"Student-t MLE fit: df={df_t:.2f}, loc={loc_t:.5f}, scale={sc_t:.5f}")

rows = []
for a in ALPHAS:
    rows.append({"alpha": a, "empirical_left": r.quantile(a),
                 "normal": stats.norm.ppf(a, r.mean(), r.std()),
                 "student_t": stats.t.ppf(a, df_t, loc_t, sc_t)})
tq = pd.DataFrame(rows).set_index("alpha")
tq["emp/normal"] = tq["empirical_left"] / tq["normal"]
say("\nLeft-tail quantiles (unconditional, full sample):\n" + tq.to_string(float_format=lambda v: f"{v:.5f}"))
save_table(tq, "02_unconditional_quantiles")

rows = []
for a in [0.01, 0.05, 0.10]:
    rows.append({"tail_prob": a, "left_q": r.quantile(a), "right_q": r.quantile(1 - a),
                 "|left|/right": abs(r.quantile(a)) / r.quantile(1 - a)})
asym = pd.DataFrame(rows).set_index("tail_prob")
say("\nTail asymmetry (|left quantile| / right quantile; >1 = heavier left tail):\n"
    + asym.to_string(float_format=lambda v: f"{v:.4f}"))
k = int(0.05 * n)
say(f"\nHill tail index (top 5% = {k} obs):  left tail alpha = {hill(-r[r < 0], int(0.05 * (r < 0).sum())):.2f}"
    f"   right tail alpha = {hill(r[r > 0], int(0.05 * (r > 0).sum())):.2f}  "
    "(finite 4th moment requires alpha > 4)")

worst = pd.DataFrame({"log_ret": r, "rv5": rv, "z=r/sqrt(rv5)": r / np.sqrt(rv),
                      "jump_ratio": (rv - bv).clip(lower=0) / rv}).nsmallest(10, "log_ret")
say("\n10 worst days:\n" + worst.to_string(float_format=lambda v: f"{v:.5f}"))
save_table(worst, "02_worst_days")

fig, ax = plt.subplots(1, 3, figsize=(13, 4))
xs = np.linspace(r.min(), r.max(), 600)
ax[0].hist(r, bins=120, density=True, alpha=0.55, color="C0", label="empirical")
ax[0].plot(xs, stats.norm.pdf(xs, r.mean(), r.std()), "k--", lw=1.2, label="Normal")
ax[0].plot(xs, stats.t.pdf(xs, df_t, loc_t, sc_t), "r-", lw=1.2, label=f"Student-t (df={df_t:.1f})")
ax[0].set_yscale("log"); ax[0].set_ylim(1e-3, None)
ax[0].set_title("Return density (log y-axis)"); ax[0].legend()
probs = (np.arange(1, n + 1) - 0.5) / n
srt = np.sort(r.values)
for a_, (th, lab) in zip(ax[1:], [(stats.norm.ppf(probs, r.mean(), r.std()), "Normal"),
                                  (stats.t.ppf(probs, df_t, loc_t, sc_t), f"Student-t (df={df_t:.1f})")]):
    a_.scatter(th, srt, s=3, alpha=0.5)
    lim = [min(th.min(), srt.min()), max(th.max(), srt.max())]
    a_.plot(lim, lim, "r-", lw=1)
    a_.set_xlabel(f"{lab} quantiles"); a_.set_ylabel("Sample quantiles")
    a_.set_title(f"QQ-plot vs {lab}")
save_fig(fig, "fig02_return_distribution")

# =================================================== 3. DEPENDENCE AND VOL CLUSTERING
section("3. SERIAL DEPENDENCE, VOLATILITY CLUSTERING, PERSISTENCE")
series = {"r": r, "|r|": r.abs(), "r^2": r ** 2, "sqrt(rv5)": np.sqrt(rv), "log(rv5)": np.log(rv)}
rows = []
for nm, s in series.items():
    row = {"series": nm}
    a1 = acf(s, 1)[1]
    row["acf_lag1"] = a1
    for L in (10, 22):
        q, p = ljung_box(s, L)
        row[f"LB({L}) Q"], row[f"LB({L}) p"] = q, p
    rows.append(row)
tdep = pd.DataFrame(rows).set_index("series")
say("Autocorrelation and Ljung-Box tests:\n" + tdep.to_string(float_format=lambda v: f"{v:.4g}"))
save_table(tdep, "03_autocorrelation_tests")
for L in (5, 10):
    lm, p = arch_lm(r, L)
    say(f"ARCH-LM test on returns, {L} lags: LM = {lm:.1f}, p = {p:.3g}")
for nm, s in [("log_ret", r), ("log(rv5)", np.log(rv))]:
    st, lag = adf(s.values)
    say(f"ADF({nm}): stat = {st:.2f} (lag {lag}); crit 1%/5% = -3.43/-2.86 -> "
        f"{'stationary' if st < -2.86 else 'unit root not rejected'}")
for nm, s in [("log(rv5)", np.log(rv)), ("|r|", r.abs())]:
    est = []
    for pw_ in (0.5, 0.55, 0.65):
        dh, se = gph(s.values, pw_)
        est.append(f"m=n^{pw_}: d={dh:.2f} (se {se:.2f})")
    say(f"GPH fractional-integration estimate for {nm}:  " + ";  ".join(est))
say("  -> persistent, LONG-MEMORY-LIKE volatility dynamics (d around 0.54-0.58; ADF still rejects a unit root). "
    "GPH is sensitive to bandwidth, structural breaks and regime changes, and some estimates exceed 0.5, "
    "so this is NOT proof of a stable stationary long-memory process. Multi-horizon (day/week/month) "
    "averages as in HAR are a natural way to capture such persistence.")
a_lv = acf(np.log(rv), 100)
say(f"ACF of log(rv5) at lags 1/5/22/60/100: "
    f"{a_lv[1]:.3f} / {a_lv[5]:.3f} / {a_lv[22]:.3f} / {a_lv[60]:.3f} / {a_lv[100]:.3f}  (slow hyperbolic decay)")

fig, ax = plt.subplots(2, 3, figsize=(13, 6.5))
bound = 1.96 / np.sqrt(n)
for a_, (nm, s) in zip(ax.flat[:5], series.items()):
    ac = acf(s, 60)
    a_.bar(range(1, 61), ac[1:], width=0.8, color="C0")
    a_.axhline(bound, color="r", ls="--", lw=0.8); a_.axhline(-bound, color="r", ls="--", lw=0.8)
    a_.set_title(f"ACF of {nm}"); a_.set_xlabel("lag")
for nm, s, c in [("|r|", r.abs(), "C1"), ("sqrt(rv5)", np.sqrt(rv), "C3"), ("log(rv5)", np.log(rv), "C2")]:
    ax.flat[5].plot(range(1, 251), acf(s, 250)[1:], lw=1.2, color=c, label=nm)
ax.flat[5].axhline(0, color="k", lw=0.5); ax.flat[5].legend()
ax.flat[5].set_title("Long-memory view (lags up to 250)"); ax.flat[5].set_xlabel("lag")
save_fig(fig, "fig03_autocorrelation")

# =========================================================== 4. REALISED MEASURES
section("4. REALISED MEASURES: rv5, bv, JUMPS, AND HOW MUCH THEY EXPLAIN")
ratio_var = (r ** 2).mean() / rv.mean()
say(f"mean(r^2) / mean(rv5) = {ratio_var:.3f}  -> rv5 averages ~{1 / ratio_var:.0%} of the close-to-close "
    "squared return. This is CONSISTENT WITH rv5 covering only part of the close-to-close variance "
    "(e.g. trading hours only), but the gap is not necessarily overnight variance: the README does not say "
    "how rv5 treats non-trading hours.")
say(f"Median of r^2/rv5 = {(r ** 2 / rv).median():.3f}  (expected ~0.455 if r|rv ~ N(0, rv))")
corr_tab = pd.DataFrame({"r^2": r ** 2, "|r|": r.abs(), "rv5": rv, "bv": bv})
say("\nPearson correlations:\n" + corr_tab.corr().to_string(float_format=lambda v: f"{v:.3f}"))
say("Spearman correlations:\n" + corr_tab.corr(method="spearman").to_string(float_format=lambda v: f"{v:.3f}"))
sl, ic, rr, _, _ = stats.linregress(np.log(rv), np.log(r ** 2 + 1e-12))
say(f"log(r^2) on log(rv5): slope = {sl:.3f}, R^2 = {rr ** 2:.3f}")

JR = rv - bv                       # raw difference (can be negative: sampling noise)
J = JR.clip(lower=0)               # positive-part jump variation proxy
RJ = J / rv
say(f"\nRaw difference rv5 - bv: mean = {JR.mean():.3e}, share negative (rv5 < bv) = {(JR < 0).mean():.1%}")
say(f"Positive-part jump variation PROXY J = max(rv5 - bv, 0) (not a test-based jump identification): "
    f"share of days with J = 0: {(J == 0).mean():.1%}")
say(f"Jump ratio RJ = J/rv5: mean = {RJ.mean():.3f}, median = {RJ.median():.3f}, "
    f"95th pct = {RJ.quantile(.95):.3f}, 99th = {RJ.quantile(.99):.3f}; share RJ>0.3: {(RJ > 0.3).mean():.1%}")
say(f"corr(RJ_t, log rv5_t+1) = {np.corrcoef(RJ[:-1], np.log(rv.shift(-1))[:-1])[0, 1]:.3f}   "
    f"corr(RJ_t, |r_t+1|) = {np.corrcoef(RJ[:-1], r.abs().shift(-1)[:-1])[0, 1]:.3f}")
say(f"corr(RJ_t, r_t) = {np.corrcoef(RJ, r)[0, 1]:.3f}   corr(RJ_t, |r_t|) = {np.corrcoef(RJ, r.abs())[0, 1]:.3f}")

# standardised returns: which scale makes returns closest to normal?
ew = (r ** 2).ewm(alpha=0.06, adjust=False).mean()          # RiskMetrics lambda = 0.94
sd_ = np.sqrt(rv)                                         # daily realised volatility
scales = {
    "rv5_t (daily)": sd_,
    "5d mean of sqrt(rv5)": sd_.rolling(5).mean(),
    "22d mean of sqrt(rv5)": sd_.rolling(22).mean(),
    "avg of d/w/m": (sd_ + sd_.rolling(5).mean() + sd_.rolling(22).mean()) / 3,
    "EWMA(0.94) of r^2": np.sqrt(ew),
}
rows = []
z0 = (r / np.sqrt(rv)).dropna()
rows.append({"standardisation": "r_t / sqrt(rv5_t)  (ex-post, same day)", "std": z0.std(), "skew": stats.skew(z0),
             "ex_kurt": stats.kurtosis(z0), "q01": z0.quantile(.01), "q05": z0.quantile(.05),
             "q10": z0.quantile(.10)})
zs = {}
for nm, sc in scales.items():
    z = (r.shift(-1) / sc).dropna()
    zs[nm] = z
    rows.append({"standardisation": f"r_t+1 / [{nm}]_t  (ex-ante)", "std": z.std(),
                 "skew": stats.skew(z), "ex_kurt": stats.kurtosis(z), "q01": z.quantile(.01),
                 "q05": z.quantile(.05), "q10": z.quantile(.10)})
rz = pd.DataFrame(rows).set_index("standardisation")
say("\nStandardised returns (raw r has std 0.0120, ex-kurt 8.2; Normal has q01/q05/q10 = -2.33/-1.64/-1.28):\n"
    + rz.to_string(float_format=lambda v: f"{v:.3f}"))
say("NOTE: the same-day (ex-post) standardisation r_t/sqrt(rv5_t) is only descriptive: rv5 and the "
    "close-to-close return need not cover the same period, and the value is unknown when forecasting. "
    "The ex-ante rows (previous-day information) are the ones relevant for VaR forecasting.")
save_table(rz, "04_standardised_returns")

fig, ax = plt.subplots(2, 2, figsize=(11, 8))
a_ = ax[0, 0]
a_.hexbin(np.log10(rv), np.log10(bv), gridsize=70, bins="log", cmap="viridis", mincnt=1)
lim = [np.log10(min(rv.min(), bv.min())), np.log10(max(rv.max(), bv.max()))]
a_.plot(lim, lim, "r-", lw=1); a_.set_xlabel("log10 rv5"); a_.set_ylabel("log10 bv")
a_.set_title(f"rv5 vs bv (corr {np.corrcoef(rv, bv)[0, 1]:.2f})")
a_ = ax[0, 1]
m = r ** 2 > 0
a_.hexbin(np.log10(rv[m]), np.log10(r[m] ** 2), gridsize=70, bins="log", cmap="viridis", mincnt=1)
a_.plot(lim, lim, "r-", lw=1); a_.set_xlabel("log10 rv5"); a_.set_ylabel("log10 r^2")
a_.set_title("Noisy squared return vs realised variance")
a_ = ax[1, 0]
a_.plot(df.index, RJ.rolling(22).mean(), lw=0.9, color="C4")
a_.set_title("Jump ratio RJ = max(rv5-bv,0)/rv5, 22-day mean"); a_.set_ylabel("RJ")
a_ = ax[1, 1]
bins = np.linspace(-6, 6, 100)
a_.hist(r / r.std(), bins=bins, density=True, alpha=0.4, label="r / std(r)")
a_.hist(zs["5d mean of sqrt(rv5)"], bins=bins, density=True, alpha=0.4, label="r_t+1 / 5d mean of sqrt(rv5)")
a_.hist(z0, bins=bins, density=True, alpha=0.4, label="r_t / sqrt(rv5_t)")
a_.plot(bins, stats.norm.pdf(bins), "k--", lw=1, label="N(0,1)")
a_.set_yscale("log"); a_.set_ylim(1e-4, None); a_.legend(fontsize=7)
a_.set_title("Same-day standardisation looks near-normal; ex-ante keeps heavier tails")
save_fig(fig, "fig04_realised_measures")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
n_pts = 400
for nm, z, c in [("raw r (std-scaled)", (r / r.std()).dropna(), "C0"),
                 ("r_t+1 / rv5_t", zs["rv5_t (daily)"], "C1"),
                 ("r_t+1 / 5d mean sqrt(rv5)", zs["5d mean of sqrt(rv5)"], "C2"),
                 ("r_t+1 / 22d mean sqrt(rv5)", zs["22d mean of sqrt(rv5)"], "C3")]:
    z = np.sort(((z - z.mean()) / z.std()).values)
    pr = (np.arange(1, len(z) + 1) - 0.5) / len(z)
    ax[0].plot(stats.norm.ppf(pr), z, ".", ms=2, label=nm, color=c)
ax[0].plot([-5, 5], [-5, 5], "k-", lw=0.8); ax[0].set_xlim(-4.5, 4.5); ax[0].set_ylim(-10, 8)
ax[0].set_xlabel("Normal quantiles"); ax[0].set_ylabel("Sample quantiles (standardised)")
ax[0].legend(fontsize=7, markerscale=4); ax[0].set_title("QQ-plot of (standardised) returns")
ax[1].bar(range(len(rz)), rz["ex_kurt"], color=["C5"] + ["C0"] * (len(rz) - 1))
ax[1].set_xticks(range(len(rz)))
ax[1].set_xticklabels(["ex-post r_t/sv_t"] + [f"ex-ante: {k_}" for k_ in scales], rotation=60, ha="right", fontsize=7)
ax[1].axhline(stats.kurtosis(r), color="r", ls="--", lw=1, label="raw r"); ax[1].legend()
ax[1].set_title("Excess kurtosis by scaling choice")
save_fig(fig, "fig05_standardised_returns")

# ======================================================= 5. LEVERAGE AND CALENDAR
section("5. LEVERAGE EFFECT AND CALENDAR EFFECTS")
lrv = np.log(rv)
lrv_next = lrv.shift(-1)
say(f"corr(r_t, log rv5_t+1)           = {np.corrcoef(r[:-1], lrv_next[:-1])[0, 1]:.3f}")
say(f"corr(r_t, log rv5_t+1 - log rv5_t) = {np.corrcoef(r[:-1], (lrv_next - lrv)[:-1])[0, 1]:.3f}")
neg = r < 0
nxt = np.sqrt(rv.shift(-1))
say(f"mean next-day sqrt(rv5) after r<0: {nxt[neg].mean():.5f}  after r>=0: {nxt[~neg].mean():.5f}  "
    f"ratio = {nxt[neg].mean() / nxt[~neg].mean():.3f}")
nxt_r = r.shift(-1)
say(f"std of next-day return after r<0: {nxt_r[neg].std():.5f}  after r>=0: {nxt_r[~neg].std():.5f}")
big = r < r.quantile(0.05)
say(f"After the worst 5% of days: mean next-day r = {nxt_r[big].mean():.5f}, "
    f"next-day std = {nxt_r[big].std():.5f}, next-day 5% quantile = {nxt_r[big].quantile(.05):.4f}")

# News-impact curve: next-day log rv5 NOT explained by past vol (HAR residual), by decile of r_t.
# (Using the raw change in log rv5 would be confounded by mean reversion after extreme |r|.)
Xh = pd.DataFrame({"lv_d": lrv, "lv_w": np.log(rv.rolling(5).mean()), "lv_m": np.log(rv.rolling(22).mean()),
                   "y": lrv_next}).dropna()
Ah = np.column_stack([np.ones(len(Xh)), Xh[["lv_d", "lv_w", "lv_m"]].values])
bh = np.linalg.lstsq(Ah, Xh["y"].values, rcond=None)[0]
har_res = pd.Series(Xh["y"].values - Ah @ bh, index=Xh.index)
dec = pd.qcut(r.reindex(har_res.index), 10, labels=False)
g = pd.DataFrame({"dec": dec, "res": har_res}).groupby("dec")["res"]
news = pd.DataFrame({"mean": g.mean(), "se": g.std() / np.sqrt(g.count())})
say("\nNews-impact: mean HAR residual of log rv5_t+1 by decile of r_t (0 = worst returns; "
    "positive = next-day vol higher than past vol implies):\n" + news.to_string(float_format=lambda v: f"{v:.4f}"))
save_table(news, "05_news_impact_deciles")

wd = pd.DataFrame({"r": r, "abs_r": r.abs(), "sv": np.sqrt(rv), "wd": r.index.dayofweek})
wtab = wd.groupby("wd").agg(n=("r", "size"), mean_r=("r", "mean"), std_r=("r", "std"),
                            mean_abs_r=("abs_r", "mean"), mean_sqrt_rv=("sv", "mean"))
wtab.index = ["Mon", "Tue", "Wed", "Thu", "Fri"]
kw = stats.kruskal(*[wd.loc[wd.wd == i, "abs_r"] for i in range(5)])
say("\nDay-of-week:\n" + wtab.to_string(float_format=lambda v: f"{v:.5f}"))
say(f"Kruskal-Wallis on |r| across weekdays: H = {kw.statistic:.2f}, p = {kw.pvalue:.3f}")
save_table(wtab, "05_weekday")

fig, ax = plt.subplots(1, 3, figsize=(13, 4))
ax[0].bar(news.index, news["mean"], yerr=1.96 * news["se"], color="C3", capsize=2)
ax[0].set_xlabel("Decile of r_t (0 = worst)"); ax[0].set_ylabel("mean HAR residual of log rv5_t+1")
ax[0].set_title("News-impact curve (vol surprise by return decile)")
x_ = np.arange(5); w_ = 0.38
ax[1].bar(x_ - w_ / 2, wtab["mean_abs_r"], w_, label="mean |r|")
ax[1].bar(x_ + w_ / 2, wtab["mean_sqrt_rv"], w_, label="mean sqrt(rv5)")
ax[1].set_xticks(x_); ax[1].set_xticklabels(wtab.index); ax[1].set_ylim(0, wtab[["mean_abs_r", "mean_sqrt_rv"]].values.max() * 1.3)
ax[1].legend(ncol=2, loc="upper center"); ax[1].set_title("Day-of-week")
roll = pd.Series(r.values[:-1], index=r.index[:-1]).rolling(500).corr(pd.Series(lrv_next.values[:-1], index=r.index[:-1]))
ax[2].plot(roll.index, roll, color="C0"); ax[2].axhline(0, color="k", lw=0.6)
ax[2].set_title("Rolling 500d corr(r_t, log rv5_t+1)  (leverage stability)")
save_fig(fig, "fig06_leverage_calendar")

# ============================================================ 6. REGIMES AND SUBSAMPLES
section("6. TIME VARIATION, REGIMES AND SUB-SAMPLES")
yr = df.groupby(df.index.year).apply(lambda g: pd.Series({
    "n": len(g), "ann_vol_r": g.log_ret.std() * np.sqrt(252),
    "ann_vol_rv5": np.sqrt(g.rv5.mean() * 252), "skew": stats.skew(g.log_ret),
    "ex_kurt": stats.kurtosis(g.log_ret), "q01": g.log_ret.quantile(.01), "q05": g.log_ret.quantile(.05),
    "q10": g.log_ret.quantile(.10), "n(|r|>3%)": (g.log_ret.abs() > 0.03).sum()}), include_groups=False)
say("By calendar year:\n" + yr.to_string(float_format=lambda v: f"{v:.4f}"))
save_table(yr, "06_by_year")

periods = {"2000-2007 (dot-com + calm)": ("2000-01-01", "2007-12-31"),
           "2008-2009 (GFC)": ("2008-01-01", "2009-12-31"),
           "2010-2018 (recovery, 2011 & 2015 stress)": ("2010-01-01", "2018-12-31")}
rows = {nm: desc(r[a:b]) for nm, (a, b) in periods.items()}
rows["Full sample"] = desc(r)
sub = pd.DataFrame(rows).T[["n", "std", "skew", "ex_kurt", "q01", "q05", "q10", "min"]]
say("\nSub-samples:\n" + sub.to_string(float_format=lambda v: f"{v:.5f}"))
save_table(sub, "06_subsamples")
fq = {a: r.quantile(a) for a in ALPHAS}
say("\nViolation rate of the FULL-SAMPLE unconditional quantile within each sub-sample "
    "(shows regime-dependence of a static VaR):")
for nm, (a, b) in periods.items():
    rr_ = r[a:b]
    say(f"  {nm}: " + "  ".join(f"{int(al * 100)}%: {(rr_ < fq[al]).mean():.2%}" for al in ALPHAS))

# ex-ante regimes (percentile of the 22-day vol among the previous 1000 days)
svm = np.sqrt(rv.rolling(22).mean())
rank = svm.rolling(1000).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)
reg = pd.cut(rank, [-0.001, 1 / 3, 2 / 3, 1.001], labels=["low", "mid", "high"])
rg = pd.DataFrame({"reg": reg, "r_next": r.shift(-1)}).dropna()
rtab = rg.groupby("reg", observed=True)["r_next"].agg(
    n="size", std="std", q01=lambda x: x.quantile(.01), q05=lambda x: x.quantile(.05),
    q10=lambda x: x.quantile(.10))
say("\nEx-ante volatility regimes (22d vol percentile vs previous 1000 days); next-day return distribution:\n"
    + rtab.to_string(float_format=lambda v: f"{v:.5f}"))
save_table(rtab, "06_exante_regimes")

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ax[0].bar(yr.index, yr["ann_vol_r"], alpha=0.6, label="std(r)*sqrt(252)")
ax[0].plot(yr.index, yr["ann_vol_rv5"], "ro-", ms=3, label="sqrt(252*mean rv5)")
ax[0].legend(); ax[0].set_title("Annualised volatility by year")
ax[1].plot(yr.index, yr["q01"], "o-", label="1%"); ax[1].plot(yr.index, yr["q05"], "s-", label="5%")
ax[1].plot(yr.index, yr["q10"], "^-", label="10%")
for al, c in zip(ALPHAS, ["C0", "C1", "C2"]):
    ax[1].axhline(fq[al], color=c, ls=":", lw=0.9)
ax[1].legend(); ax[1].set_title("Yearly empirical quantiles (dotted: full sample)")
cols = {"low": "C2", "mid": "C1", "high": "C3"}
rr_ = rank.dropna()
ax[2].semilogy(svm.index, svm * np.sqrt(252), color="grey", lw=0.5)
for k_, c in cols.items():
    idx = reg[reg == k_].index
    ax[2].scatter(idx, (svm * np.sqrt(252))[idx], s=1.5, color=c, label=k_)
ax[2].legend(markerscale=5); ax[2].set_title("Ex-ante vol regimes (22d vol rank in previous 1000d)")
save_fig(fig, "fig07_regimes")

# ================================================ 7. HISTORICAL SIMULATION PREVIEW
section("7. PRELIMINARY HISTORICAL SIMULATION (BASELINE)")
# Final experimental design:
#   Main analysis       : W = 1000, forecasts 2004-02-12 -> end   (window + 22-day feature warm-up)
#   Robustness analysis : W = 500/1000/1500/2000 on ONE common sample 2008-02-05 -> end
# The two samples differ, so their failure rates must NOT be compared with each other.
MAIN_W = 1000
MAIN_START = MAIN_W + 22
ROB_WINS = [500, 1000, 1500, 2000]
ROB_START = max(ROB_WINS) + 22


def hs_eval(w, start):
    out = []
    for a in ALPHAS:
        q = r.rolling(w).quantile(a).shift(1)           # VaR for day t uses returns up to t-1
        h = (r.iloc[start:] < q.iloc[start:]).astype(int).values
        _, p_u = kupiec(h, a)
        _, p_i = christoffersen_ind(h)
        out.append({"window": w, "alpha": a, "N": len(h), "hits": int(h.sum()), "expected": a * len(h),
                    "rate": h.mean(), "Kupiec_p": p_u, "Christoffersen_ind_p": p_i,
                    "P(hit|prev hit)": (h[1:][h[:-1] == 1].mean() if h[:-1].sum() else np.nan)})
    return out


hs_main = pd.DataFrame(hs_eval(MAIN_W, MAIN_START))
say(f"MAIN analysis: W={MAIN_W}, forecasts {r.index[MAIN_START].date()} -> {r.index[-1].date()} "
    f"(N={n - MAIN_START})\n" + hs_main.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
save_table(hs_main, "07_hs_main", index=False)

hs_rob = pd.DataFrame([row for w_ in ROB_WINS for row in hs_eval(w_, ROB_START)])
say(f"\nROBUSTNESS analysis: common sample {r.index[ROB_START].date()} -> {r.index[-1].date()} "
    f"(N={n - ROB_START}); not comparable with the main-analysis table\n"
    + hs_rob.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
save_table(hs_rob, "07_hs_robustness", index=False)

byy = {}
for a in ALPHAS:
    q = r.rolling(MAIN_W).quantile(a).shift(1)
    h = (r < q) & (np.arange(n) >= MAIN_START)
    byy[f"{int(a * 100)}%"] = h.groupby(h.index.year).sum()
byy = pd.DataFrame(byy)
byy["days"] = pd.Series(1, index=r.index[MAIN_START:]).groupby(lambda i: i.year).sum()
byy = byy.dropna(subset=["days"]).astype(int)          # keep only years inside the main sample
say(f"\nHS(W={MAIN_W}) violations by year (main sample):\n" + byy.to_string())
save_table(byy, "07_hs_main_violations_by_year")

fig, ax = plt.subplots(figsize=(12, 4.5))
ax.plot(r.index, r, lw=0.4, color="grey")
for a, c in zip(ALPHAS, ["C3", "C1", "C0"]):
    q = r.rolling(MAIN_W).quantile(a).shift(1)
    ax.plot(q.index, q, lw=1, color=c, label=f"HS({MAIN_W}) VaR {int(a * 100)}%")
q1 = r.rolling(MAIN_W).quantile(0.01).shift(1)
hh = (r < q1) & (np.arange(n) >= MAIN_START)
ax.scatter(r.index[hh], r[hh], s=10, color="k", zorder=5, label="1% violations (main sample)")
ax.axvline(r.index[MAIN_START], color="k", ls=":", lw=0.8)
ax.set_title(f"Historical simulation (W={MAIN_W}): slow to react, violations cluster in 2007-2008")
ax.legend(ncol=4, fontsize=8)
save_fig(fig, "fig08_hs_preview")

# ============================================= 8. FEATURE CONSTRUCTION AND CHECKS
section("8. FEATURE CONSTRUCTION, SPECIFICATION CHECKS, PREDICTABILITY, TEST-SAMPLE POWER")
sd = np.sqrt(rv)
F = pd.DataFrame(index=df.index)
F["log_ret"] = r
F["ret_neg"] = r.clip(upper=0)
F["abs_ret"] = r.abs()
# Main HAR volatility predictors (spec A): averages of DAILY realised volatilities
F["sv_d"] = sd
F["sv_w"] = sd.rolling(5).mean()
F["sv_m"] = sd.rolling(22).mean()
# Alternative spec B: square root of the average realised VARIANCE
F["sv_w_B"] = np.sqrt(rv.rolling(5).mean())
F["sv_m_B"] = np.sqrt(rv.rolling(22).mean())
# Alternative spec C: log of average realised variance
F["lv_d"] = np.log(rv)
F["lv_w"] = np.log(rv.rolling(5).mean())
F["lv_m"] = np.log(rv.rolling(22).mean())
# Descriptive-only variables (NOT used in the main models)
F["sbv_d"] = np.sqrt(bv)
F["jump_raw"] = JR
F["jump_positive"] = J
F["jump_ratio"] = RJ
feat_cols = list(F.columns)
F["y_next"] = r.shift(-1)
F = F.dropna(subset=feat_cols)
F.to_csv(os.path.join(args.out, "features.csv"))
say(f"Saved features.csv: {F.shape[0]} rows ({F.index[0].date()} -> {F.index[-1].date()}); "
    "first 21 days dropped for the 22-day averages; last row has y_next = NaN (forecast origin).")
say("Main model inputs: sv_d, sv_w, sv_m. ret_neg, sbv_d and the jump variables are kept only as "
    "descriptive evidence / future-research material (deliberately excluded from the main models).")

cc = F.dropna()[feat_cols + ["y_next"]].copy()
cc["|y_next|"] = cc["y_next"].abs()
sp = cc.corr(method="spearman")[["y_next", "|y_next|"]].drop(["y_next", "|y_next|"])
say("\nSpearman correlation of each feature (time t) with the next-day return and |return|:\n"
    + sp.to_string(float_format=lambda v: f"{v:.3f}"))
save_table(sp, "08_feature_target_corr")

heat_cols = ["log_ret", "ret_neg", "sv_d", "sv_w", "sv_m", "sbv_d", "jump_ratio", "y_next", "|y_next|"]
fig, ax = plt.subplots(figsize=(7.5, 6.5))
sns.heatmap(cc[heat_cols].corr(method="spearman"), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax,
            annot_kws={"size": 8}, cbar_kws={"shrink": 0.7})
ax.set_title("Spearman correlation: features at t vs target r_t+1")
save_fig(fig, "fig09_feature_correlation")

# --- feature-specification check (A: mean of sqrt, B: sqrt of mean, C: log) ---
specA, specB, specC = ["sv_d", "sv_w", "sv_m"], ["sv_d", "sv_w_B", "sv_m_B"], ["lv_d", "lv_w", "lv_m"]


def vif(X):
    out = []
    for c in X.columns:
        others = [x for x in X.columns if x != c]
        A_ = np.column_stack([np.ones(len(X)), X[others].values])
        b = np.linalg.lstsq(A_, X[c].values, rcond=None)[0]
        e = X[c].values - A_ @ b
        out.append(((X[c] - X[c].mean()) ** 2).sum() / (e @ e))
    return out


vt = pd.DataFrame({"A: mean of sqrt(rv5)": vif(cc[specA]), "B: sqrt of mean rv5": vif(cc[specB]),
                   "C: log of mean rv5": vif(cc[specC])}, index=["daily", "weekly (5d)", "monthly (22d)"])
say("\nVIF of the three-scale HAR predictors under alternative definitions "
    "(overlap is a built-in feature of HAR; high VIF is not a reason to drop weekly/monthly terms):\n"
    + vt.to_string(float_format=lambda v: f"{v:.2f}"))
say(f"corr(A weekly, B weekly) = {np.corrcoef(cc['sv_w'], cc['sv_w_B'])[0, 1]:.4f};  "
    f"corr(A monthly, B monthly) = {np.corrcoef(cc['sv_m'], cc['sv_m_B'])[0, 1]:.4f}")
save_table(vt, "08_vif_specs")

# --- illustrative linear QR: heterogeneity ablation and specification comparison ---
# ONE fixed split (train < 2010, test >= 2010), full-train coefficients: a sanity check on direction,
# NOT the rolling-window design and not a basis for conclusions.
try:
    from sklearn.linear_model import QuantileRegressor
    split = "2010-01-01"
    idx = cc.index
    tr_i, te_i = idx[idx < split][:-1], idx[idx >= split]
    yv = cc["y_next"]

    def pin(y_, q_, a_):
        u = y_ - q_
        return np.mean(np.maximum(a_ * u, (a_ - 1) * u))

    qr_specs = {"A: daily only": (["sv_d"], 100), "A: daily + weekly": (["sv_d", "sv_w"], 100),
                "A: daily + weekly + monthly (main)": (specA, 100),
                "B: sqrt of mean variance (d/w/m)": (specB, 100), "C: log-RV (d/w/m)": (specC, 1)}
    rows, fits = [], {}
    for nm, (cols_, sc) in qr_specs.items():
        row = {"spec": nm}
        for a in ALPHAS:
            m_ = QuantileRegressor(quantile=a, alpha=0, solver="highs").fit(cc.loc[tr_i, cols_].values * sc,
                                                                            yv[tr_i].values)
            q_ = m_.predict(cc.loc[te_i, cols_].values * sc)
            fits[(nm, a)] = q_
            row[f"pinball{int(a * 100)}% (x1e4)"] = pin(yv[te_i].values, q_, a) * 1e4
            row[f"viol{int(a * 100)}%"] = (yv[te_i].values < q_).mean()
        rows.append(row)
    row = {"spec": "HS (W=1000), reference"}
    for a in ALPHAS:
        qh = r.rolling(1000).quantile(a).reindex(te_i).values
        row[f"pinball{int(a * 100)}% (x1e4)"] = pin(yv[te_i].values, qh, a) * 1e4
        row[f"viol{int(a * 100)}%"] = (yv[te_i].values < qh).mean()
    rows.append(row)
    qrt = pd.DataFrame(rows).set_index("spec")
    say(f"\nILLUSTRATIVE linear QR (train {tr_i[0].date()}-{tr_i[-1].date()}, n={len(tr_i)}; "
        f"test {te_i[0].date()}-{te_i[-1].date()}, n={len(te_i)}; single fixed split):\n"
        + qrt.to_string(float_format=lambda v: f"{v:.4f}"))
    mk = "A: daily + weekly + monthly (main)"
    cross = ((fits[(mk, .01)] > fits[(mk, .05)]) | (fits[(mk, .05)] > fits[(mk, .10)])).sum()
    say(f"Quantile-crossing days for the main spec on the test sample: {cross} of {len(te_i)}")
    save_table(qrt, "08_qr_spec_comparison")
except ImportError:
    say("\n(scikit-learn not available: illustrative QR comparison skipped)")

# --- volatility predictability (HAR on log rv5): descriptive evidence that volatility is forecastable ---
Hd = F.copy()
Hd["y"] = lrv.shift(-1).reindex(Hd.index)
Hd = Hd.dropna(subset=["y"])
split = "2010-01-01"
tr, te = Hd[Hd.index < split].iloc[:-1], Hd[Hd.index >= split]
hspecs = {"AR(1): lv_d": ["lv_d"],
          "HAR: lv_d, lv_w, lv_m": ["lv_d", "lv_w", "lv_m"],
          "HAR + ret_neg + jump_ratio (descriptive)": ["lv_d", "lv_w", "lv_m", "ret_neg", "jump_ratio"]}
rows = []
for nm, cols_ in hspecs.items():
    b, t, r2_in = ols_nw(Hd["y"], Hd[cols_])
    btr = ols_nw(tr["y"], tr[cols_])[0]
    pred = np.column_stack([np.ones(len(te)), te[cols_].values]) @ btr
    r2_oos = 1 - ((te["y"] - pred) ** 2).sum() / ((te["y"] - tr["y"].mean()) ** 2).sum()
    rows.append({"model": nm, "R2_in_sample": r2_in, "R2_OOS(2010+, train<2010)": r2_oos})
    if "ret_neg" in cols_:
        ext = pd.DataFrame({"coef": b, "NW t-stat": t}, index=["const"] + cols_)
har = pd.DataFrame(rows).set_index("model")
say("\nPredicting log rv5_t+1 (volatility is forecastable):\n" + har.to_string(float_format=lambda v: f"{v:.3f}"))
say("\nExtended HAR coefficients (full sample, Newey-West t-stats, 10 lags):\n"
    + ext.to_string(float_format=lambda v: f"{v:.3f}"))
save_table(har, "08_har_predictability")

# --- sample sizes and statistical power for the two designs ---
N_main, N_rob = n - MAIN_START, n - ROB_START
sp_tab = pd.DataFrame([
    {"design": "Main (W=1000)", "first_forecast": r.index[MAIN_START].date(), "N": N_main,
     "exp_viol_1%": 0.01 * N_main, "exp_viol_5%": 0.05 * N_main, "exp_viol_10%": 0.10 * N_main},
    {"design": "Robustness (W=500..2000)", "first_forecast": r.index[ROB_START].date(), "N": N_rob,
     "exp_viol_1%": 0.01 * N_rob, "exp_viol_5%": 0.05 * N_rob, "exp_viol_10%": 0.10 * N_rob}]).set_index("design")
say("\nForecast samples and expected violations:\n" + sp_tab.to_string(float_format=lambda v: f"{v:.1f}"))
save_table(sp_tab, "08_test_sample_sizes")

rows = []
for lab, N_ in [("Main", N_main), ("Robustness", N_rob)]:
    for a in ALPHAS:
        rows.append({"design": lab, "N": N_, "alpha": a, "power vs true=1.5*alpha": kupiec_power(N_, a, 1.5 * a),
                     "power vs true=2*alpha": kupiec_power(N_, a, 2 * a)})
pw = pd.DataFrame(rows).set_index(["design", "alpha"])
say("\nExact power of the 5% Kupiec test:\n" + pw.to_string(float_format=lambda v: f"{v:.3f}"))
save_table(pw, "08_kupiec_power")

LOG.close()
print(f"\nDone. Outputs written to: {os.path.abspath(args.out)}")

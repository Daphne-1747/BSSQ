"""Run with Python 3, pandas, NumPy and Matplotlib from any working directory."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results/evaluation"
OUT = ROOT / "results/diagnostics/figures"
OUT.mkdir(parents=True, exist_ok=True)
MODELS = ["HS", "GARCH-t", "HAR-D", "HAR-DW", "HAR-DWM", "HAR-DWM-21d",
          "MLP-QR", "LSTM-L5", "LSTM-L10", "LSTM-L22"]
TAILS = [0.01, 0.05, 0.10]
COLORS = dict(zip(MODELS, ["#555555", "#805A9E", "#52827D", "#9A6C14", "#48678A",
                          "#205989", "#B04D21", "#128176", "#744E82", "#887529"]))
STYLES = dict(zip(MODELS, ["-", "--", ":", "-.", "-", "-", "--", "-", "-.", ":"]))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelcolor": "#26333D",
                     "axes.edgecolor": "#82909A", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.axisbelow": True, "pdf.fonttype": 42,
                     "axes.titlelocation": "left", "axes.titleweight": "bold", "legend.frameon": False})

d = pd.read_csv(SOURCE / "plotting_data/daily_forecasts_hits_losses.csv.gz", parse_dates=["date"])
t = pd.read_csv(SOURCE / "full_sample_performance_table.csv").set_index(["model", "alpha"])
idx = pd.MultiIndex.from_product([MODELS, TAILS], names=["model", "alpha"])
t = t.loc[idx].copy()
assert len(d) == 2618 * len(idx) and not d.duplicated(["date", "model", "alpha"]).any()
assert d.groupby("date").size().eq(len(idx)).all() and d.groupby("date").realized_return.nunique().eq(1).all()
delta = d.realized_return - d.forecast_quantile
np.testing.assert_array_equal(d.hit, (delta < 0).astype(int))
np.testing.assert_allclose(d.pinball, delta * (d.alpha - d.hit), atol=1e-14, rtol=1e-10)
summary = d.groupby(["model", "alpha"]).agg(hits=("hit", "sum"), loss=("pinball", "mean")).loc[idx]
np.testing.assert_array_equal(t.actual_hits, summary.hits)
np.testing.assert_allclose(t.mean_pinball_x10000, 10000 * summary.loss, atol=1e-10)
t["loss"] = summary.loss * 10000
t["eligible"] = (t.uc_p >= 0.05) & (t.cc_p >= 0.05)
dates = pd.DatetimeIndex(sorted(d.date.unique()))
assert len(dates) == 2618 and (dates < "2010-01-01").sum() == 482
by_series = d.set_index(["model", "alpha", "date"]).sort_index()


def date_axes(ax):
    ax.set_xlim(dates[0], dates[-1])
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(axis="y", color="#DDE2E5", lw=0.65)


def save(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=320, bbox_inches="tight", pad_inches=0.09)
    fig.savefig(OUT / (name + ".pdf"), bbox_inches="tight", pad_inches=0.09,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def model_line(ax, m, data, width=0.85):
    ax.plot(data.index, data, color=COLORS[m], ls=STYLES[m], lw=width, label=m)


fig, axs = plt.subplots(2, 1, sharex=True, sharey=True, figsize=(9.5, 5.45))
for ax, tail in zip(axs, TAILS[1:]):
    r = by_series.loc["HAR-DWM-21d", tail].realized_return * 100
    ax.vlines(r.index, 0, r, color="#B9BFC6", linewidth=0.44, label="Realized return")
    for m in ["HAR-DWM-21d", "MLP-QR", "LSTM-L5"]:
        model_line(ax, m, by_series.loc[m, tail].forecast_quantile * 100, 0.85)
    ax.set_title(f"{tail:.0%} tail", fontsize=10)
    ax.set_ylabel("Log return (%)")
    date_axes(ax)
axs[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.12), ncol=4, fontsize=9)
fig.subplots_adjust(hspace=0.28, top=0.90)
save(fig, "matched_var")

fig, axs = plt.subplots(1, 3, sharey=True, figsize=(10.0, 4.9))
for ax, tail in zip(axs, TAILS):
    vals = t.xs(tail, level="alpha").loc[MODELS]
    raw = vals.loss.idxmin()
    eligible = vals.loc[vals.eligible, "loss"].idxmin()
    y = np.arange(len(vals))
    bars = ax.barh(y, vals.loss, color=["#1F6377" if ok else "#C9D1D5" for ok in vals.eligible],
                   height=0.66)
    for pos, (name, row) in enumerate(vals.iterrows()):
        mark = ("*" if name == raw else "") + ("†" if name == eligible else "")
        ax.annotate(f"{row.loss:.4f}{mark}", (row.loss, pos), (3, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=7.7)
    ax.set_xlim(0, vals.loss.max() * 1.43)
    ax.set_title(f"{tail:.0%} tail", fontsize=11)
    ax.set_yticks(y, MODELS)
    ax.grid(axis="x", color="#E0E4E6", lw=0.65)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
axs[0].invert_yaxis()
fig.supxlabel("Mean pinball loss × 10,000", y=0.01, fontsize=10)
fig.tight_layout(rect=(0, 0.025, 1, 1))
save(fig, "pinball_by_tail")

fig, axs = plt.subplots(3, 2, sharex=True, sharey="row", figsize=(10.2, 7.15))
for row, tail in enumerate(TAILS):
    for col, group in enumerate([MODELS[:5], MODELS[5:]]):
        ax = axs[row, col]
        ax.axvspan(dates[0], pd.Timestamp("2010-01-01"), color="#E8E2D8", lw=0, zorder=-1)
        ax.axhline(0, color="#394958", lw=0.65)
        for m in group:
            hit = by_series.loc[m, tail].hit
            excess = (hit - tail).cumsum()
            assert np.isclose(excess.iloc[-1], t.loc[(m, tail), "actual_hits"] - len(hit) * tail)
            model_line(ax, m, excess, 1.0)
        date_axes(ax)
        if row == 0:
            ax.set_title(["Daily refits", "21-day refits"][col], fontsize=11)
        if col == 0:
            ax.set_ylabel(f"{tail:.0%} tail\nExcess breaches")
        if row == 2:
            handles = [Line2D([], [], color=COLORS[m], ls=STYLES[m], lw=1.5, label=m) for m in group]
            ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3,
                      fontsize=8, handlelength=2, columnspacing=1.1)
fig.subplots_adjust(hspace=0.21, wspace=0.09, bottom=0.15)
save(fig, "cumulative_breaches")

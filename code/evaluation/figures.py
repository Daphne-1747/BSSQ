"""Render the VaR and sensitivity figures from the audited, saved plotting data."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/evaluation"
DATA = OUT / "plotting_data"
FIG = OUT / "figures"
ALPHAS = (0.01, 0.05, 0.10)
PRINCIPAL = ("HS", "GARCH-t", "HAR-DWM-21d", "MLP-QR", "LSTM-L5")
MATCHED = PRINCIPAL[2:]
LOOKBACK = ("LSTM-L5", "LSTM-L10", "LSTM-L22")
CLASSICAL = ("HS", "GARCH-t", "HAR-D", "HAR-DW", "HAR-DWM")
COLORS = {"HS": "#746343", "GARCH-t": "#007962", "HAR-DWM-21d": "#005C9E",
          "MLP-QR": "#BC4A13", "LSTM-L5": "#833B84", "HAR-D": "#833B84",
          "HAR-DW": "#005C9E", "HAR-DWM": "#BC4A13", "LSTM-L10": "#007962",
          "LSTM-L22": "#BC4A13"}
STYLES = {"HS": "--", "GARCH-t": "-", "HAR-DWM-21d": "-", "MLP-QR": "-.",
          "LSTM-L5": "-", "HAR-D": ":", "HAR-DW": "-", "HAR-DWM": "-."}
MARKERS = ["o", "s", "^", "D", "v"]
INK = "#22343B"
RET = "#848C93"
SHADE = "#F3E9DB"
START = pd.Timestamp("2008-02-05")
END = pd.Timestamp("2018-06-27")
SPLIT = pd.Timestamp("2010-01-01")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": INK,
                     "axes.edgecolor": "#9BA2A6", "axes.labelsize": 10, "axes.titlesize": 12,
                     "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": .65, "text.color": INK, "xtick.color": INK,
                     "ytick.color": INK, "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "legend.frameon": False, "savefig.facecolor": "white", "path.simplify": False})


def finish(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300, facecolor="white")
    plt.close(fig)


def panel(ax, title):
    ax.set_title(title, loc="left", pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D8DDDF", linewidth=.5)
    ax.tick_params(length=3, width=.6)


def month_axis(ax, short=False):
    ax.set_xlim(START, SPLIT - pd.Timedelta(days=1) if short else END)
    if short:
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[3, 6, 9, 12]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    else:
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def stress_shade(ax):
    ax.axvspan(START, SPLIT, facecolor=SHADE, zorder=0)


def series_handles(models, returns=False):
    items = [Line2D([], [], color=RET, lw=1, label="Realized return")] if returns else []
    items += [Line2D([], [], color=COLORS[m], ls=STYLES[m], lw=1.7, label=m) for m in models]
    return items


def legend(fig, handles, columns, y=.985):
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.52, y), ncol=columns,
               handlelength=2.3, columnspacing=1.6, handletextpad=.5)


def forecast_lines(ax, data, lw):
    benchmark = data[data.model == "HAR-DWM-21d"]
    ax.plot(benchmark.date, benchmark.realized_return * 100, color=RET, lw=lw * .65,
            alpha=.70, zorder=1)
    for m in PRINCIPAL:
        g = data[data.model == m]
        ax.plot(g.date, 100 * g.forecast_quantile, color=COLORS[m],
                ls=STYLES[m], lw=lw, zorder=2, alpha=.92)
    ax.axhline(0, color=INK, lw=.45, alpha=.6, zorder=1)
    ax.set_ylabel("Log return (%)")


def hit_rows(ax, data, width, counts=False):
    for i, m in enumerate(PRINCIPAL):
        g = data[(data.model == m) & (data.hit == 1)]
        ax.vlines(g.date, i - .32, i + .32, color=COLORS[m], lw=width)
        ax.axhline(i + .5, color="#D4D8DA", lw=.45)
        if counts:
            ax.text(1.012, i, str(len(g)), ha="left", va="center", fontsize=9,
                    transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(PRINCIPAL)), labels=PRINCIPAL)
    ax.set_ylim(len(PRINCIPAL) - .5, -.5)
    ax.grid(False)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.spines["left"].set_visible(False)


def fig06(daily):
    fig, axs = plt.subplots(3, 1, sharex=True, sharey=True, figsize=(11.4, 7.7))
    fig.subplots_adjust(left=.09, right=.982, bottom=.068, top=.876, hspace=.34)
    handles = series_handles(PRINCIPAL, returns=True)
    handles += [Line2D([], [], marker="o", ms=3.5, color="none", markeredgecolor=INK,
                       label="HAR-DWM-21d violation"),
                Patch(facecolor=SHADE, label="GFC-related stress")]
    legend(fig, handles, 4)
    for i, (ax, a) in enumerate(zip(axs, ALPHAS)):
        g = daily[daily.alpha == a]
        panel(ax, f"{'ABC'[i]}   {a:.0%} VaR")
        stress_shade(ax)
        forecast_lines(ax, g, lw=.64)
        hits = g[(g.model == "HAR-DWM-21d") & (g.hit == 1)]
        ax.scatter(hits.date, 100 * hits.realized_return, s=8, facecolors="none",
                   edgecolors=INK, linewidths=.45, zorder=4)
    month_axis(axs[-1])
    finish(fig, "fig06_full_sample_var_forecasts")


def fig07(daily):
    g = daily[(daily.alpha == .01) & (daily.date < SPLIT)]
    fig, axs = plt.subplots(2, 1, sharex=True, figsize=(11.4, 6.4),
                            gridspec_kw={"height_ratios": [2.6, 1]})
    fig.subplots_adjust(left=.135, right=.96, top=.884, bottom=.085, hspace=.31)
    legend(fig, series_handles(PRINCIPAL, returns=True), 6)
    panel(axs[0], "A   Daily returns and 1% forecast quantiles")
    forecast_lines(axs[0], g, lw=1.05)
    panel(axs[1], "B   Violation dates by model")
    hit_rows(axs[1], g, width=1.35, counts=True)
    axs[1].text(1.012, 1.035, "Hits", fontsize=8.5, transform=axs[1].transAxes, ha="left")
    month_axis(axs[1], short=True)
    finish(fig, "fig07_gfc_var_forecasts")


def fig08(daily):
    fig, axs = plt.subplots(3, 1, sharex=True, figsize=(11.4, 6.7))
    fig.subplots_adjust(left=.135, right=.947, top=.903, bottom=.076, hspace=.38)
    legend(fig, [Patch(facecolor=SHADE, label="GFC-related stress"),
                 Line2D([], [], marker="|", ms=10, color=INK, ls="", label="One violation date")], 2)
    for i, (ax, a) in enumerate(zip(axs, ALPHAS)):
        panel(ax, f"{'ABC'[i]}   {a:.0%} VaR")
        stress_shade(ax)
        hit_rows(ax, daily[daily.alpha == a], width=.40, counts=True)
        ax.text(1.012, 1.035, "Hits", fontsize=8.5, transform=ax.transAxes, ha="left")
    month_axis(axs[-1])
    finish(fig, "fig08_violation_timeline")


def fig09(daily):
    fig, axs = plt.subplots(3, 1, sharex=True, sharey=True, figsize=(11.4, 7.0))
    fig.subplots_adjust(left=.092, right=.982, top=.901, bottom=.072, hspace=.38)
    legend(fig, series_handles(MATCHED) + [Patch(facecolor=SHADE, label="GFC-related stress")], 4)
    for i, (ax, a) in enumerate(zip(axs, ALPHAS)):
        panel(ax, f"{'ABC'[i]}   {a:.0%} VaR")
        stress_shade(ax)
        for m in MATCHED:
            g = daily[(daily.model == m) & (daily.alpha == a)]
            ax.plot(g.date, g.rolling60_pinball_x10000, lw=1.15, color=COLORS[m], ls=STYLES[m])
        ax.set_ylabel("Loss × 10,000")
    axs[0].set_ylim(bottom=0)
    month_axis(axs[-1])
    finish(fig, "fig09_rolling_pinball_loss")


def supplementary():
    periods = ["full", "GFC-related stress", "Post-GFC"]
    d = pd.read_csv(DATA / "lookback_performance.csv")
    fig, axs = plt.subplots(1, 3, sharey=True, figsize=(11.4, 3.3))
    fig.subplots_adjust(left=.15, right=.97, bottom=.19, top=.735, wspace=.2)
    for i, (ax, a) in enumerate(zip(axs, ALPHAS)):
        panel(ax, f"{'ABC'[i]}   {a:.0%} VaR")
        for j, m in enumerate(LOOKBACK):
            g = d[(d.alpha == a) & (d.model == m)].set_index("period").loc[periods]
            ax.scatter(g.mean_pinball_x10000, np.arange(3) + (j - 1) * .16,
                       color=COLORS[m], marker=MARKERS[j], s=35, label=m, zorder=3)
        ax.set_yticks(range(3), labels=["Full sample", "GFC-related stress", "Post-GFC"])
        ax.set_ylim(2.45, -.45)
        ax.set_xlabel("Mean loss × 10,000")
        ax.grid(axis="x", color="#D8DDDF", linewidth=.5)
    handles, _ = axs[0].get_legend_handles_labels()
    legend(fig, handles, 3)
    finish(fig, "figS1_lookback_performance")

    d = pd.read_csv(DATA / "classical_windows.csv")
    d = d[d.period == "full"]
    fig, axs = plt.subplots(1, 3, figsize=(11.4, 3.8))
    fig.subplots_adjust(left=.08, right=.982, bottom=.166, top=.76, wspace=.26)
    for i, (ax, a) in enumerate(zip(axs, ALPHAS)):
        panel(ax, f"{'ABC'[i]}   {a:.0%} VaR")
        for j, m in enumerate(CLASSICAL):
            g = d[(d.alpha == a) & (d.model == m)].sort_values("window")
            ax.plot(g.window, g.mean_pinball_x10000, color=COLORS[m], ls=STYLES[m],
                    marker=MARKERS[j], ms=5, lw=1.15, label=m)
        ax.set_xticks([500, 1000, 1500, 2000])
        ax.set_xlabel("Estimation window (days)")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axs[0].set_ylabel("Mean loss × 10,000")
    handles, _ = axs[0].get_legend_handles_labels()
    legend(fig, handles, 5)
    finish(fig, "figS2_classical_window_sensitivity")

    d = pd.read_csv(DATA / "seed_stability.csv", dtype={"seed": str})
    fig, axs = plt.subplots(1, 3, sharey=True, figsize=(11.4, 3.6))
    fig.subplots_adjust(left=.105, right=.978, bottom=.17, top=.76, wspace=.24)
    for i, (ax, a) in enumerate(zip(axs, ALPHAS)):
        panel(ax, f"{'ABC'[i]}   {a:.0%} VaR")
        neural = ["MLP-QR", *LOOKBACK]
        for j, m in enumerate(neural):
            g = d[(d.model == m) & (d.alpha == a)].set_index("seed")
            values = g.loc[["42", "123", "2026", "3407", "8888"], "mean_pinball_x10000"]
            ax.scatter(values, j + np.linspace(-.13, .13, 5), color=RET, s=18)
            ax.scatter(g.loc["ensemble", "mean_pinball_x10000"], j, color=COLORS["HAR-DWM-21d"],
                       marker="D", edgecolors="white", linewidths=.6, s=48, zorder=3)
        ax.set_yticks(range(4), labels=neural)
        ax.set_ylim(3.5, -.5)
        ax.set_xlabel("Mean loss × 10,000")
        ax.grid(axis="x", color="#D8DDDF", linewidth=.5)
    handles = [Line2D([], [], marker="o", ls="", color=RET, label="Individual seed"),
               Line2D([], [], marker="D", ls="", color=COLORS["HAR-DWM-21d"], label="Five-seed ensemble")]
    legend(fig, handles, 2)
    finish(fig, "figS3_seed_variability")


def run():
    FIG.mkdir(exist_ok=True)
    daily = pd.read_csv(DATA / "daily_forecasts_hits_losses.csv.gz", parse_dates=["date"])
    if daily.duplicated(["date", "model", "alpha"]).any() or len(daily) != 78540:
        raise ValueError("Invalid plotting grid; first rerun performance.py")
    for render in (fig06, fig07, fig08, fig09):
        render(daily)
    supplementary()


if __name__ == "__main__":
    run()

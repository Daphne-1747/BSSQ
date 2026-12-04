"""Draw all seven report-specific figures from the dated SPY observations and saved forecasts."""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
from scipy.stats import norm
from matplotlib.patches import FancyBboxPatch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from model_names import display_name

WINDOWS = (500, 1000, 1500, 2000)
MODELS = ("HS", "GARCH-t", "HAR-QR")
TAILS = ("0.01", "0.05", "0.1")
STRESS_START, STRESS_END = "2008-02-05", "2009-12-31"
BLUE, RUST, TEAL = "#234b70", "#a65329", "#287567"
GRAY, PALE = "#707d89", "#adb8c2"
REPORT_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.edgecolor": "#535c62",
    "axes.linewidth": 0.7,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#dce1e3",
    "grid.linewidth": 0.5,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "savefig.facecolor": "white",
}


def save(fig, output, number):
    fig.savefig(output / f"figure-{number}.png", dpi=220)
    plt.close(fig)


def time_series(data, output):
    fig, axes = plt.subplots(
        2, 1, figsize=(8.6, 3.7), sharex=True, layout="constrained"
    )
    for ax in axes:
        ax.axvspan(
            pd.Timestamp(STRESS_START),
            pd.Timestamp(STRESS_END),
            color="#e7e9e9",
            zorder=0,
        )
        ax.margins(x=0.008)
    axes[0].plot(data.index, 100 * data.log_ret, color=BLUE, lw=0.50)
    axes[0].set_ylabel("Log return (%)")
    axes[1].plot(data.index, 100 * np.sqrt(data.rv5), color=RUST, lw=0.55)
    axes[1].set(ylabel="Realized volatility (%)", ylim=(0, None))
    axes[1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    save(fig, output, 1)


def distribution(data, output):
    fig, (qq, acf) = plt.subplots(1, 2, figsize=(8.6, 2.95), layout="constrained")
    returns = 100 * data.log_ret
    p = (np.arange(len(returns)) + 0.5) / len(returns)
    theoretical = norm.ppf(p, loc=returns.mean(), scale=returns.std(ddof=1))
    ordered = np.sort(returns)
    lo, hi = np.floor(ordered[0]), np.ceil(ordered[-1])
    qq.plot([lo, hi], [lo, hi], ls="--", color=GRAY, lw=0.85)
    qq.scatter(theoretical, ordered, s=4, linewidths=0, color=BLUE, alpha=0.8)
    qq.set(
        xlabel="Normal quantile (%)",
        ylabel="Empirical quantile (%)",
        title="Normal Q–Q plot",
    )
    lags = np.arange(1, 101)
    for series, label, color in (
        (data.log_ret, "Return", GRAY),
        (np.log(data.rv5), "Log realized variance", BLUE),
        (data.log_ret.abs(), "Absolute return", RUST),
    ):
        centered = (series - series.mean()).to_numpy()
        denom = np.dot(centered, centered)
        values = [np.dot(centered[:-k], centered[k:]) / denom for k in lags]
        acf.plot(lags, values, color=color, lw=1.15, label=label)
    acf.axhline(0, color=GRAY, lw=0.6)
    acf.set(
        xlabel="Lag (trading observations)",
        ylabel="Autocorrelation",
        title="Volatility persistence",
    )
    acf.legend(loc="upper right")
    save(fig, output, 2)


def classical_stress(returns, predictions, output):
    q = predictions.loc[STRESS_START:STRESS_END]
    y = 100 * returns.loc[q.index]
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 5.05), sharex=True)
    for ax, tail in zip(axes, TAILS):
        ax.plot(y.index, y, color=PALE, lw=0.65, label="Realized return")
        for model, color, style in zip(MODELS, (GRAY, RUST, BLUE), ("--", "-", "-")):
            ax.plot(
                q.index, 100 * q[model, tail], color=color, ls=style, lw=1, label=display_name(model)
            )
        ax.axhline(0, color=GRAY, lw=0.45)
        ax.set_ylabel(f"{float(tail):.0%} quantile (%)")
        ax.set_xlim(q.index[0], q.index[-1])
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.55, 1),
    )
    fig.subplots_adjust(left=0.085, right=0.994, top=0.93, bottom=0.065, hspace=0.15)
    save(fig, output, 3)


def window_losses(returns, forecasts, output):
    dates = forecasts[1000].index
    stress = (dates >= STRESS_START) & (dates <= STRESS_END)
    periods = (
        ("Full OOS", np.ones(len(dates), dtype=bool), BLUE, "o"),
        ("GFC stress", stress, RUST, "s"),
        ("Post-2009", dates > STRESS_END, TEAL, "^"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 2.95))
    for model, ax in zip(MODELS, axes):
        for label, mask, color, marker in periods:
            values = []
            for window in WINDOWS:
                error = returns.loc[dates] - forecasts[window][model, "0.01"]
                loss = np.maximum(0.01 * error[mask], -0.99 * error[mask]).mean()
                values.append(10000 * loss)
            ax.plot(
                WINDOWS, values, label=label, color=color, marker=marker, ms=4, lw=1.1
            )
        ax.set(title=display_name(model), xticks=WINDOWS, xlabel="Window (observations)")
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.margins(x=0.08, y=0.09)
    axes[0].set_ylabel("Mean pinball loss × 10⁴")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.52, 1.005),
    )
    fig.subplots_adjust(left=0.068, right=0.983, top=0.76, bottom=0.185, wspace=0.32)
    save(fig, output, 4)


def neural_stress(returns, predictions, output):
    q = predictions.loc[STRESS_START:STRESS_END]
    r = returns.loc[q.index] * 100
    fig, ax = plt.subplots(figsize=(8.6, 3.1))
    ax.plot(r.index, r, color="#acb4bd", lw=0.7, label="SPY return")
    for model, color in (
        ("HAR-DWM-21d", "#a85b18"),
        ("LSTM-QR", "#155077"),
    ):
        ax.plot(q.index, 100 * q[model, "0.01"], lw=1.3, color=color, label=display_name(model))
    hit = r < 100 * q["LSTM-QR", "0.01"]
    ax.scatter(
        r.index[hit], r[hit], s=17, color="#9e343a", label="LSTM exception", zorder=5
    )
    ax.axhline(0, color="#8797a0", lw=0.5)
    ax.set_ylabel("Daily return (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", ncol=2, fontsize=8)
    fig.autofmt_xdate(rotation=0)
    fig.tight_layout()
    fig.savefig(output / "figure-5.png", dpi=165)
    plt.close(fig)


def read_forecast(path, expected_dates):
    q = pd.read_csv(path, header=[0, 1], index_col=0, parse_dates=True)
    if not q.index.equals(expected_dates):
        raise ValueError(
            f"Forecast dates differ from the common evaluation calendar: {path}"
        )
    return q


def canvas():
    f, a = plt.subplots(figsize=(8, 4.15))
    a.set(xlim=(0, 1), ylim=(0, 1))
    a.axis("off")
    f.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    return f, a


def box(a, x, y, w, h, s, color):
    a.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=.007,rounding_size=.013",
            facecolor=color,
            edgecolor="#517182",
            lw=1,
        )
    )
    a.text(x, y, s, ha="center", va="center", fontsize=10, color="#193547")


def arrow(a, x, y, u, v):
    a.annotate(
        "", (u, v), (x, y), arrowprops=dict(arrowstyle="-|>", color="#527580", lw=1.2)
    )


def save_diagram(f, output, name):
    f.savefig(output / name, dpi=230, bbox_inches="tight", pad_inches=0.03)
    plt.close(f)


def diagrams(output):
    f, a = canvas()
    box(
        a,
        0.50,
        0.91,
        0.52,
        0.10,
        "SPY daily log return and 5-minute realized variance",
        "#daeaf0",
    )
    for x, label in [
        (0.16, "Returns\nHS and GARCH-t"),
        (0.50, "Volatility summaries\nNested HAR and MLP"),
        (0.84, "Daily volatility sequence\nLSTM, L = 5 / 10 / 22"),
    ]:
        arrow(a, 0.5, 0.85, x, 0.72)
        box(a, x, 0.64, 0.29, 0.14, label, "#edf4ef")
        arrow(a, x, 0.56, 0.5, 0.44)
    box(
        a,
        0.5,
        0.36,
        0.76,
        0.14,
        "One-day return quantiles at 1%, 5% and 10%\n2,618 common dates; inputs updated each trading day",
        "#daeaf0",
    )
    for x, s in [
        (0.25, "Forecast accuracy\nMean pinball loss"),
        (0.75, "Observed breach counts\nUnconditional coverage (UC)\nConditional tests (CC and DQ)"),
    ]:
        arrow(a, 0.50, 0.28, x, 0.17)
        box(a, x, 0.1, 0.42, 0.13, s, "#f7eddc")
    save_diagram(f, output, "v5_workflow.png")
    f, a = canvas()
    for x, label, inp in [
        (0.17, "LSTM cell 1", r"$x_1$"),
        (0.5, "LSTM cell j", r"$x_j$"),
        (0.83, "LSTM cell L", r"$x_L$"),
    ]:
        box(a, x, 0.69, 0.24, 0.15, label + "\n8 hidden units", "#e5f1ef")
        a.text(x, 0.96, inp, ha="center", fontsize=13)
        arrow(a, x, 0.93, x, 0.78)
    for x, u in [(0.30, 0.37), (0.63, 0.70)]:
        for y in [0.72, 0.66]:
            arrow(a, x, y, u, y)
    a.text(0.33, 0.81, "c, h", ha="center", fontsize=9)
    a.text(0.67, 0.81, "c, h", ha="center", fontsize=9)
    arrow(a, 0.83, 0.60, 0.83, 0.46)
    box(a, 0.83, 0.37, 0.27, 0.15, "Final hidden state\n8-unit ReLU layer", "#dceaf2")
    arrow(a, 0.685, 0.37, 0.63, 0.37)
    box(a, 0.5, 0.37, 0.24, 0.15, "Affine map\nThree scores", "#dceaf2")
    arrow(a, 0.37, 0.37, 0.315, 0.37)
    box(a, 0.16, 0.37, 0.28, 0.15, "Ordered outputs\n1%, 5%, 10%", "#f7eddc")
    a.text(
        0.50,
        0.10,
        "Shared recurrent weights across time steps. Positive softplus gaps enforce quantile order.",
        ha="center",
        fontsize=10,
        color="#284658",
    )
    save_diagram(f, output, "v5_lstm.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results/report/figures",
        help="Destination for the seven manuscript figures",
    )
    output = parser.parse_args().out
    output.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(
        ROOT / "results/data/spy_data.csv", index_col=0, parse_dates=True
    )
    if not data.index.is_unique or not data.index.is_monotonic_increasing:
        raise ValueError("SPY observation dates must be unique and sorted.")
    dates = data.loc[STRESS_START:].index
    classical = ROOT / "results/classical"
    forecasts = {
        w: read_forecast(classical / f"W{w}/forecasts_W{w}.csv", dates) for w in WINDOWS
    }
    formal = read_forecast(
        ROOT / "results/backtesting/formal/combined_forecasts_W1000.csv", dates
    )
    with plt.style.context(["default", REPORT_STYLE]):
        time_series(data, output)
        distribution(data, output)
        classical_stress(data.log_ret, forecasts[1000], output)
        window_losses(data.log_ret, forecasts, output)
    with plt.style.context("default"):
        neural_stress(data.log_ret, formal, output)
        diagrams(output)
    print(f"Saved seven figures to {output.resolve()}")


if __name__ == "__main__":
    main()

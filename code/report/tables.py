"""Build the checked manuscript's empirical table rows from the archived results."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_names import display_name

TAILS = (0.01, 0.05, 0.10)
WINDOWS = (500, 1000, 1500, 2000)
MODELS = ("HS", "GARCH-t", "HAR-D", "HAR-DW", "HAR-QR")
PERIODS = {"full": "full", "crisis": "GFC-related stress", "post": "Post-GFC"}


def probability(value):
    return "<0.0001" if value < 0.0001 else f"{value:.4f}"


def coverage_probability(value, nonrejection):
    # Show the fifth decimal when rounding would hide which side of 5% applies.
    label = (
        f"{value:.5f}"
        if value != 0.05 and round(value, 4) == 0.05
        else probability(value)
    )
    return label + ("·" if nonrejection else "")


def mark_minimum(value, minimum, decimals):
    label = f"{value:.{decimals}f}"
    return f"**{label}**" if value == minimum else label


def build_tables(results):
    evaluation = results / "evaluation"
    dq = pd.read_csv(evaluation / "dq_results_v5.csv")
    report_model_order = (
        "HS", "GARCH-t", "HAR-D", "HAR-DW", "HAR-DWM", "HAR-DWM-21d",
        "MLP-QR", "LSTM-L5", "LSTM-L10", "LSTM-L22",
    )
    dq["model_order"] = pd.Categorical(dq["model"], categories=report_model_order, ordered=True)
    dq = dq.sort_values(["model_order", "alpha"])
    regimes = pd.read_csv(evaluation / "market_regime_performance_table.csv")
    classical = (
        pd.read_csv(results / "classical/all_results.csv")
        .set_index(["period", "model", "alpha", "window"])
        .Loss
    )
    statistics = pd.read_csv(
        results / "exploration/tables/01_descriptive_stats.csv", index_col=0
    )
    selection = pd.read_csv(results / "neural/tuning/final_lookback.csv")
    refresh = pd.read_csv(results / "diagnostics/har_refresh_sensitivity.csv")
    tables = {}

    tables["summary"] = []
    for name, label, scale in [
        ("log_ret", "Log return (%)", 100),
        ("rv5", "RV5 (×10,000)", 10000),
        ("bv", "BV (×10,000)", 10000),
    ]:
        row = statistics.loc[name]
        values = [scale * row[key] for key in ("mean", "median", "std", "min", "max")]
        values.extend([row["skew"], row["ex_kurt"] + 3])
        tables["summary"].append(
            [label, *[f"{value:.3f}".replace("-", "−") for value in values]]
        )

    cutoff = selection.score.min() * 1.01
    use = {
        5: "Primary LSTM",
        10: "Sensitivity",
        22: "Equal-span sensitivity",
        44: "Historical selection only",
    }
    tables["selection"] = [
        [r.L, f"{r.score:.6f}", "Yes" if r.score <= cutoff else "No", use[r.L]]
        for r in selection.sort_values("L").itertuples()
    ]
    loss = dq.pivot(index="model", columns="alpha", values="loss_x10000")
    minima = loss.min()
    tables["loss"] = [
        [model, *[mark_minimum(loss.loc[model, a], minima[a], 4) for a in TAILS]]
        for model in dq.model.unique()
    ]
    tables["lookback"] = [
        [model.split("-")[-1], *[f"{loss.loc[model, a]:.4f}" for a in TAILS]]
        for model in dq.model.unique()
        if model.startswith("LSTM-")
    ]
    tables["dq_primary"] = [
        [
            r.model,
            f"{r.alpha:.0%}",
            f"{r.dq:.3f}",
            probability(r.dq_p),
            probability(r.dq_holm),
        ]
        for r in dq[dq.primary].itertuples()
    ]
    for alpha in TAILS:
        tail = f"{round(100 * alpha):02}"
        tables[f"calibration_{tail}"] = [
            [
                r.model,
                f"{r.violation_rate:.2%}",
                r.actual_hits,
                probability(r.uc_p),
                probability(r.cc_p),
                f"{r.dq:.2f}",
                probability(r.dq_p),
                probability(r.dq_holm) if r.primary else "—",
            ]
            for r in dq[dq.alpha == alpha].itertuples()
        ]
        for period in ("crisis", "post"):
            subset = regimes[
                (regimes.alpha == alpha) & (regimes.period == PERIODS[period])
            ]
            minimum = subset.mean_pinball_x10000.min()
            tables[f"{period}_{tail}"] = [
                [
                    r.model,
                    mark_minimum(r.mean_pinball_x10000, minimum, 3),
                    r.actual_hits,
                    f"{r.expected_hits:.2f}",
                    f"{r.failure_rate:.2%}",
                    coverage_probability(r.uc_p, r.uc_nonrejection_5pct),
                    coverage_probability(r.cc_p, r.cc_nonrejection_5pct),
                    r.updating_frequency,
                ]
                for r in subset.itertuples()
            ]

    tables["ablation"] = []
    for window in WINDOWS:
        row = [window]
        for previous, extended in [("HAR-D", "HAR-DW"), ("HAR-DW", "HAR-QR")]:
            for alpha in TAILS:
                ratio = (
                    classical["full", extended, alpha, window]
                    / classical["full", previous, alpha, window]
                )
                row.append(f"{100 * (1 - ratio):+.2f}")
        tables["ablation"].append(row)

    tables["best_window"] = []
    for period in PERIODS:
        tables[f"window_{period}"] = []
    for model in MODELS:
        name = display_name(model)
        for alpha in TAILS:
            labels = [name, f"{alpha:.0%}"]
            best = labels.copy()
            for key, period in PERIODS.items():
                values = [10000 * classical[period, model, alpha, w] for w in WINDOWS]
                minimum = min(values)
                best.append(WINDOWS[values.index(minimum)])
                tables[f"window_{key}"].append(
                    labels + [mark_minimum(v, minimum, 4) for v in values]
                )
            tables["best_window"].append(best)

    tables["refresh"] = []
    for k, block in refresh[refresh.period == "full"].groupby("k"):
        delta = block.sort_values("alpha").change_vs_daily_pct
        labels = [
            ("0.000%" if v == 0 else f"{v:+.3f}%").replace("-", "−") for v in delta
        ]
        tables["refresh"].append([k, *labels])
    return tables

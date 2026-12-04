"""Rebuild full and period-specific VaR tables and plotting inputs from frozen forecasts."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/evaluation"
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code/backtesting"))
from model_names import REPORT_NAME_BY_ARCHIVE_NAME as NAMES, display_name
from backtest_saved import CLASSICAL_MODELS, FORMAL_MODELS, load_forecasts, load_returns
from evaluation import ALPHAS, PERIODS, WINDOWS, check_design

CLASSICAL = ROOT / "results/classical"
FORMAL = ROOT / "results/backtesting/formal"
NEURAL = ROOT / "results/neural/formal"
PLOT = OUT / "plotting_data"
ORDER = ["HS", "GARCH-t", "HAR-D", "HAR-DW", "HAR-DWM", "HAR-DWM-21d",
         "MLP-QR", "LSTM-L5", "LSTM-L10", "LSTM-L22"]
NN_MODELS = ("MLP-QR", "LSTM-QR", "LSTM-QR-L10", "LSTM-QR-L22")
SEEDS = (42, 123, 2026, 3407, 8888)
EXPECTED_N = {"full": 2618, "GFC-related stress": 482, "Post-GFC": 2136}
TOL = 1e-12


def score(y, q, alpha):
    residual = y - q
    return residual * (alpha - (residual < 0).astype(float))


def coverage(hits, alpha):
    """Independent count-matrix likelihood; CC conditions on the first hit in each span."""
    counts = np.bincount(hits, minlength=2)
    probabilities = np.array([1 - alpha, alpha])
    hit_rate = counts[1] / counts.sum()
    # Subtract log likelihoods in the archive's order to preserve near-unit UC p-values.
    log_ratio = (xlogy(counts, [1 - hit_rate, hit_rate]).sum()
                 - xlogy(counts, probabilities).sum())
    transitions = np.bincount(2 * hits[:-1] + hits[1:], minlength=4).reshape(2, 2)
    denominators = transitions.sum(axis=1, keepdims=True)
    estimated = np.divide(transitions, denominators, out=np.zeros((2, 2)),
                          where=denominators != 0)
    markov_ratio = xlogy(transitions, estimated / probabilities).sum()
    return chi2.sf(max(0, 2 * log_ratio), 1), chi2.sf(max(0, 2 * markov_ratio), 2)


def summary(y, q, alpha):
    h = (y < q).astype(int)
    uc, cc = coverage(h, alpha)
    return dict(n=len(h), mean_pinball=score(y, q, alpha).mean(), actual_hits=h.sum(),
                expected_hits=alpha * len(h), failure_rate=h.mean(), uc_p=uc, cc_p=cc)


def tabulate(y, forecasts):
    records = []
    for period, span in {"full": (None, None), **PERIODS}.items():
        ys = y.loc[slice(*span)]
        if len(ys) != EXPECTED_N[period]:
            raise ValueError(f"Unexpected date count in {period}")
        for (name, alpha), q in forecasts.items():
            qs = q.loc[slice(*span)]
            check_design(qs.index, ys.index)
            records.append(dict(period=period, source_model=name, alpha=alpha,
                                **summary(ys.to_numpy(), qs.to_numpy(), alpha)))
    return pd.DataFrame(records)


def verify_official(rows, reference):
    fields = {"n": "N", "actual_hits": "hits", "expected_hits": "expected",
              "failure_rate": "rate", "mean_pinball": "mean_pinball", "uc_p": "p_uc",
              "cc_p": "p_cc"}
    keys = ["period", "model", "alpha"]
    expected = pd.read_csv(reference, float_precision="round_trip").set_index(keys).sort_index()
    observed = rows.rename(columns={"source_model": "model"}).set_index(keys).sort_index()
    pd.testing.assert_index_equal(observed.index, expected.index)
    errors = {}
    for field, old_field in fields.items():
        delta = np.abs(observed[field] - expected[old_field])
        errors[field] = float(delta.max())
        np.testing.assert_allclose(observed[field], expected[old_field], rtol=0, atol=TOL)
    return errors


def verify_forecast_copies(first, second):
    error = 0.
    for key in first.keys() & second.keys():
        np.testing.assert_allclose(first[key], second[key], atol=TOL, rtol=0)
        error = max(error, float(np.max(abs(first[key] - second[key]))))
    return error


def seed_results(y, ensemble):
    raw = pd.read_csv(NEURAL / "seed_forecasts_W1000.csv", header=[0, 1, 2], index_col=0)
    raw.index = pd.to_datetime(raw.index, format="%Y-%m-%d")
    check_design(raw.index, y.index)
    raw.columns = pd.MultiIndex.from_tuples([(m, int(s), float(a)) for m, s, a in raw.columns])
    expected = {(m, s, a) for m in NN_MODELS for s in SEEDS for a in ALPHAS}
    if set(raw.columns) != expected or not raw.columns.is_unique or not np.isfinite(raw).all().all():
        raise ValueError("Invalid model/seed/tail combinations or nonfinite seed predictions")
    rows = []
    max_error = 0.
    for model in NN_MODELS:
        for alpha in ALPHAS:
            forecasts_by_seed = raw.loc[:, [(model, seed, alpha) for seed in SEEDS]]
            recomputed_seed_mean = forecasts_by_seed.mean(axis=1)
            archived_ensemble_forecast = ensemble[(model, alpha)]
            max_error = max(max_error, float((recomputed_seed_mean - archived_ensemble_forecast).abs().max()))
            np.testing.assert_allclose(recomputed_seed_mean, archived_ensemble_forecast, rtol=0, atol=TOL)
            for seed in SEEDS:
                seed_forecast = forecasts_by_seed[(model, seed, alpha)]
                seed_loss = score(y, seed_forecast, alpha)
                rows.append((display_name(model), alpha, str(seed), seed_loss.mean() * 10000))
            ensemble_loss = score(y, archived_ensemble_forecast, alpha)
            rows.append((display_name(model), alpha, "ensemble", ensemble_loss.mean() * 10000))
    pd.DataFrame(rows, columns=["model", "alpha", "seed", "mean_pinball_x10000"]).to_csv(
        PLOT / "seed_stability.csv", index=False)
    return max_error


def run():
    y = load_returns(ROOT / "results/data/spy_data.csv")
    PLOT.mkdir(parents=True, exist_ok=True)
    official_checks = {}
    window_tables = []
    for w in WINDOWS:
        directory = CLASSICAL / f"W{w}"
        columns = load_forecasts(directory / f"forecasts_W{w}.csv", y.index, CLASSICAL_MODELS)
        rows = tabulate(y, columns)
        official_checks[f"classical_W{w}"] = verify_official(rows, directory / f"backtests_W{w}.csv")
        rows["window"] = w
        window_tables.append(rows)
        if w == 1000:
            classical_w1000 = columns
    windows = pd.concat(window_tables, ignore_index=True)
    windows["model"] = windows.source_model.map(display_name)
    windows["mean_pinball_x10000"] = windows.mean_pinball * 10000
    windows.drop(columns="source_model").to_csv(PLOT / "classical_windows.csv", index=False)

    formal_w1000 = load_forecasts(FORMAL / "combined_forecasts_W1000.csv", y.index, FORMAL_MODELS)
    official_checks["formal_W1000"] = verify_official(tabulate(y, formal_w1000), FORMAL / "backtests_W1000.csv")
    neural = load_forecasts(NEURAL / "neural_forecasts_W1000.csv", y.index, NN_MODELS)
    matched = load_forecasts(FORMAL / "har_dwm_21d_W1000_oos.csv", y.index, ("HAR-DWM-21d",))
    copy_checks = {name: verify_forecast_copies(formal_w1000, data)
                   for name, data in (("classical", classical_w1000), ("neural", neural), ("matched", matched))}
    copy_checks["five_seed_mean"] = seed_results(y, formal_w1000)

    # Start in classical CSV order. Only HAR-D and HAR-DW keep their classical forecasts.
    forecasts = classical_w1000.copy()
    # Updating in place preserves overlapping keys' positions. The formal archive supplies
    # HS, GARCH-t, HAR-DWM, HAR-DWM-21d, MLP-QR, LSTM-L5, LSTM-L10 and LSTM-L22.
    forecasts.update(formal_w1000)
    if len(forecasts) != len(ORDER) * len(ALPHAS):
        raise ValueError("Combined daily table must have 30 unique model/alpha columns")
    rows = tabulate(y, forecasts)
    rows["model"] = pd.Categorical(rows.source_model.map(display_name), ORDER, ordered=True)
    rows["panel"] = rows.alpha.map({.01: "A", .05: "B", .10: "C"})
    refit_frequency_by_source_model = {
        "HS": "Daily",
        "GARCH-t": "Daily",
        "HAR-D": "Daily",
        "HAR-DW": "Daily",
        "HAR-QR": "Daily",
        "HAR-DWM-21d": "21-day",
        "MLP-QR": "21-day",
        "LSTM-QR": "21-day",
        "LSTM-QR-L10": "21-day",
        "LSTM-QR-L22": "21-day",
    }
    rows["updating_frequency"] = [refit_frequency_by_source_model[model] for model in rows.source_model]
    rows["mean_pinball_x10000"] = rows.mean_pinball * 10000
    rows["lowest_loss"] = rows.mean_pinball.eq(rows.groupby(["period", "alpha"]).mean_pinball.transform("min"))
    rows["uc_nonrejection_5pct"] = rows.uc_p >= .05
    rows["cc_nonrejection_5pct"] = rows.cc_p >= .05
    fields = ["period", "panel", "alpha", "model", "n", "mean_pinball", "mean_pinball_x10000",
              "actual_hits", "expected_hits", "failure_rate", "uc_p", "cc_p", "updating_frequency",
              "lowest_loss", "uc_nonrejection_5pct", "cc_nonrejection_5pct"]
    rows = rows[fields].sort_values(["period", "alpha", "model"])
    rows[rows.period == "full"].to_csv(OUT / "full_sample_performance_table.csv", index=False)
    rows[rows.period != "full"].to_csv(OUT / "market_regime_performance_table.csv", index=False)
    lookback_models = ("LSTM-L5", "LSTM-L10", "LSTM-L22")
    rows[rows.model.isin(lookback_models)].to_csv(PLOT / "lookback_performance.csv", index=False)

    daily_frames = []
    for (model, alpha), forecast_quantile in forecasts.items():
        daily_pinball_loss = score(y, forecast_quantile, alpha)
        hit = (y < forecast_quantile).astype(int)
        # Each full window includes the current target date and the preceding 59 trading dates.
        rolling60_pinball_x10000 = 10000 * daily_pinball_loss.rolling(60, min_periods=60).mean()
        frame = pd.DataFrame({
            "model": display_name(model),
            "alpha": alpha,
            "realized_return": y,
            "forecast_quantile": forecast_quantile,
            "hit": hit,
            "pinball": daily_pinball_loss,
            "rolling60_pinball_x10000": rolling60_pinball_x10000,
        })
        daily_frames.append(frame.rename_axis("date").reset_index())
    daily = pd.concat(daily_frames, ignore_index=True)
    if daily.duplicated(["date", "model", "alpha"]).any() or len(daily) != 78540:
        raise ValueError("Invalid daily model/date/quantile grid")
    daily.to_csv(PLOT / "daily_forecasts_hits_losses.csv.gz", index=False,
                 compression={"method": "gzip", "mtime": 0})
    audit = dict(oos_dates=len(y), first=str(y.index[0].date()), last=str(y.index[-1].date()),
                 main_unique_model_date_alpha=len(daily), missing_or_nonfinite_forecasts=0,
                 duplicate_model_date_alpha=0, all_forecasts_match_raw_return_dates=True,
                 all_models_use_same_raw_returns=True, classical_window_count=len(WINDOWS),
                 period_counts=EXPECTED_N, official_reference_tolerance=TOL,
                 official_max_absolute_errors=official_checks, forecast_source_max_absolute_errors=copy_checks,
                 cc_convention="Conditional on first indicator within each period; N-1 transitions.",
                 hit_convention="Strict realized return < forecast quantile; return units are decimal.",
                 rolling_convention="Trailing 60 observed target days including current; first 59 blank.",
                 source_precedence="Formal W1000 for eight models; classical W1000 adds HAR-D and HAR-DW.")
    (OUT / "performance_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(rows.loc[rows.lowest_loss, ["period", "alpha", "model", "mean_pinball_x10000"]].to_string(index=False))


if __name__ == "__main__":
    run()

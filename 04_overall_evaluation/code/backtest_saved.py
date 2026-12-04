"""Recreate the classical and formal VaR tables from saved OOS forecasts.

Run from any working directory with Python, NumPy, pandas and SciPy.
--out names a new directory. --verify also checks the packaged reference CSVs.
No model fitting is performed.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from evaluation import (
    ALPHAS, MAIN_WINDOW, OOS_END, OOS_N, OOS_START, PERIODS, WINDOWS,
    backtest_table, check_design, main_table,
)


ROOT = Path(__file__).resolve().parents[2]
CLASSICAL_MODELS = ("HS", "GARCH-t", "HAR-D", "HAR-DW", "HAR-QR")
FORMAL_MODELS = ("HS", "GARCH-t", "HAR-QR", "HAR-DWM-21d", "MLP-QR",
                 "LSTM-QR", "LSTM-QR-L10", "LSTM-QR-L22")
ABS_TOL = 1e-12


def load_returns(path):
    raw = pd.read_csv(path, index_col=0)
    raw.index = pd.to_datetime(raw.index, format="%Y-%m-%d", errors="raise")
    if raw.index.hasnans or not raw.index.is_unique or not raw.index.is_monotonic_increasing:
        raise ValueError(f"{path}: raw dates must be unique and increasing")
    y = raw.loc[OOS_START:OOS_END, "log_ret"].astype(float)
    if (len(y) != OOS_N or y.index[0] != pd.Timestamp(OOS_START)
            or y.index[-1] != pd.Timestamp(OOS_END)):
        raise ValueError(f"{path}: expected {OOS_N} dates from {OOS_START} to {OOS_END}")
    if not np.isfinite(y.to_numpy()).all():
        raise ValueError(f"{path}: nonfinite OOS return")
    return y


def load_forecasts(path, dates, models):
    forecasts = pd.read_csv(path, header=[0, 1], index_col=0)
    forecasts.index = pd.to_datetime(forecasts.index, format="%Y-%m-%d", errors="raise")
    check_design(forecasts.index, dates)
    forecasts.columns = pd.MultiIndex.from_tuples(
        [(model, float(alpha)) for model, alpha in forecasts.columns]
    )
    expected = {(model, alpha) for model in models for alpha in ALPHAS}
    if not forecasts.columns.is_unique or set(forecasts.columns) != expected:
        raise ValueError(f"{path}: unexpected or missing model/alpha columns")
    forecasts = forecasts.astype(float)
    if not np.isfinite(forecasts.to_numpy()).all():
        raise ValueError(f"{path}: nonfinite forecast")
    return {key: forecasts[key] for key in forecasts.columns}


def verify_table(table, reference):
    saved = pd.read_csv(reference, index_col=[0, 1, 2], float_precision="round_trip")
    pd.testing.assert_index_equal(table.index, saved.index, exact=True)
    pd.testing.assert_index_equal(table.columns, saved.columns, exact=True)
    for column in ("N", "hits", "Hits"):
        if column in saved:
            np.testing.assert_array_equal(table[column], saved[column])
    np.testing.assert_allclose(table, saved, atol=ABS_TOL, rtol=0, equal_nan=True)
    return (table - saved).abs().max().max()


def specifications():
    for w in WINDOWS:
        section = Path("classical") / f"W{w}"
        source = ROOT / "02_classical_models/results" / f"W{w}"
        yield section, w, source, f"forecasts_W{w}.csv", CLASSICAL_MODELS, "HS"
    source = ROOT / "04_overall_evaluation/results/formal"
    yield (Path("formal"), MAIN_WINDOW, source, f"combined_forecasts_W{MAIN_WINDOW}.csv",
           FORMAL_MODELS, "HAR-DWM-21d")


def run(destination, verify):
    if destination.exists():
        raise FileExistsError(f"output already exists: {destination}")
    y = load_returns(ROOT / "data/spy_data.csv")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".var-backtest-") as temp:
        staged = Path(temp) / "results"
        for section, w, source, filename, models, benchmark in specifications():
            forecasts = load_forecasts(source / filename, y.index, models)
            full = backtest_table(y, forecasts, periods=PERIODS, enforce_design=True,
                                  expected_index=y.index)
            main = main_table(full, benchmark=benchmark)
            output = staged / section
            output.mkdir(parents=True)
            full.to_csv(output / f"backtest_results_W{w}.csv")
            main.to_csv(output / f"main_table_W{w}.csv")
            message = f"{section}: {len(full)} rows, relative loss benchmark {benchmark}"
            if verify:
                full_diff = verify_table(full, source / f"backtests_W{w}.csv")
                main_diff = verify_table(main, source / f"main_table_W{w}.csv")
                message += f", max absolute errors {full_diff:.3g} (full), {main_diff:.3g} (main)"
            print(message)
        if destination.exists():
            raise FileExistsError(f"output already exists: {destination}")
        staged.rename(destination)
    print(f"Saved 10 tables to {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new results directory")
    parser.add_argument("--verify", action="store_true",
                        help="compare to packaged tables (absolute tolerance 1e-12)")
    args = parser.parse_args()
    try:
        run(args.out.resolve(), args.verify)
    except (AssertionError, KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"Backtest failed: {exc}\n")

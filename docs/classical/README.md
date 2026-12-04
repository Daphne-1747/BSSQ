# SPY classical VaR forecasting — reproducible stage 2

Run from this directory with Python 3.10+:

```bash
pip install -r requirements.txt
python 02_classical_models.py --data spy_data.csv --output results --workers 4
python verify_results.py
python make_figures.py
```

All four windows (500, 1000, 1500, 2000) use the same 2,618 target dates, 2008-02-05 to 2018-06-27. `--limit 5 --workers 1 --output smoke` runs a short smoke test, not an OOS evaluation. On Windows, process spawning is protected by the main guard. The input is the provided SPY CSV. Returns and volatility are multiplied by 100 during estimation and forecasts are restored to decimal returns. `rv5` is treated as realized variance; confirm its units with the data provider. BV is excluded from the primary specifications. HS uses NumPy linear interpolation. GARCH uses a constant mean, standardized Student-t likelihood, fixed window-local exponentially weighted initial variance (up to 75 earliest returns, decay .94, demeaned by window mean), persistence constrained at .9999, nu in [2.05, 200], and daily re-estimation using L-BFGS-B. Warm starts do not replace refitting; periodic cold starts and retry are used. No failed estimate is silently filled. This is an independent implementation, not the `arch` library. HAR uses exact quantile regression with a warm-started vertex algorithm, LP fallback and regular objective audits; all three horizons are fitted for all four windows. Independently estimated quantiles are sorted at each target date, retaining raw results. Main model `HAR-QR` is HAR-DWM.

Outputs: `results/all_results.csv` is the compact table across windows, models, quantiles and periods; `backtests_W*.csv` contains background IND and LR statistics; `forecasts_W*.csv` and `raw_forecasts_W*.csv` use a two-row header (model, alpha) indexed by target date; `garch_params_W*.csv`, `qr_coefficients_W*.csv`, `qr_diagnostics_W*.csv`, `crossing_summary.csv` provide audit details. `verification.log` documents the independent checks. `conclusions.md` is a draft for the classical-model stage, not the final neural comparison. `figures/` contains plots. No DM, DQ or bootstrap tests are used. `evaluation.py` is based on the user's simplified version and enforces exact date equality when requested.

To integrate future neural forecasts, use the canonical target date index from `spy_data.csv`, align both return and forecast Series exactly, and call `backtest_table(..., enforce_design=True, expected_index=idx)`. An LSTM using all HAR features plus a sequence lookback may require extra history for the earliest W=2000 fit; check this before locking the neural comparison. If necessary, use a common revised target index for every model rather than evaluating each model on different dates.

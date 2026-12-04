"""Reconstruct range flags, HAR refresh sensitivity, and elapsed fit summaries."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/diagnostics"
A = np.array([.01, .05, .10])
FORMAL = ROOT / "results/backtesting/formal"


def range_check(vol, positions, forecasts, returns):
    records = []
    for offset in range(0, len(positions), 21):
        block = positions[offset:offset + 21]
        anchor = block[0]
        sequences = vol[block[:, None] + np.arange(-5, 0)]
        for reference, left_out in [("final_refit_1000", 0), ("epoch_selection_900", 100)]:
            # Unique days underlying the five-lag inputs of the eligible target dates.
            observed = vol[anchor - 1000 - 5:anchor - left_out - 1]
            lo, hi = observed.min(), observed.max()
            for t, seq in zip(forecasts.index[offset:offset + len(block)], sequences):
                records.append(dict(date=t, anchor=forecasts.index[offset], reference=reference,
                                    minimum=lo, maximum=hi, latest=seq[-1], seq_min=seq.min(),
                                    seq_max=seq.max(), any_high=seq.max() > hi, any_low=seq.min() < lo,
                                    latest_high=seq[-1] > hi, latest_low=seq[-1] < lo))
    flags = pd.DataFrame(records)
    flags = flags[flags.date <= pd.Timestamp("2009-12-31")].copy()
    flags.to_csv(OUT / "gfc_input_range_dates.csv", index=False)
    rows = []
    for reference, frame in flags.groupby("reference"):
        for scope in ("any", "latest"):
            flag = frame[scope + "_high"] | frame[scope + "_low"]
            for label, dates in [("outside", frame.date[flag]), ("inside", frame.date[~flag])]:
                for model in ["LSTM-QR", "HAR-DWM-21d"]:
                    for a in A:
                        hits = int((returns.loc[dates] < forecasts.loc[dates, (model, str(a))]).sum())
                        rows.append(dict(reference=reference, scope=scope, group=label, model=model,
                                         alpha=a, n=len(dates), hits=hits, expected=len(dates)*a,
                                         rate=hits/len(dates) if len(dates) else np.nan))
    pd.DataFrame(rows).to_csv(OUT / "gfc_input_range_hits.csv", index=False)


def har_refresh(data, positions, forecasts):
    vol = 100*np.sqrt(data.rv5)
    x = np.column_stack([np.ones(len(data)), vol, vol.rolling(5).mean(), vol.rolling(22).mean()])[positions-1]
    coefs = pd.read_csv(ROOT / "results/classical/W1000/qr_coefficients_W1000.csv",
                        parse_dates=["date"]).query("model == 'HAR-QR'").sort_values(["date", "alpha"])
    assert coefs.date.drop_duplicates().tolist() == list(forecasts.index)
    np.testing.assert_equal(coefs.alpha.to_numpy().reshape(-1, 3), np.tile(A, (len(x), 1)))
    beta = coefs[["intercept_pct","daily","weekly","monthly"]].to_numpy().reshape(-1,3,4)
    rows = []
    for k in (1, 5, 21, 42, 63):
        anchors = np.arange(len(x))//k*k
        q = np.sort(np.einsum("ij,iaj->ia", x, beta[anchors]), axis=1)/100
        if k in (1, 21):
            model = "HAR-QR" if k == 1 else "HAR-DWM-21d"
            np.testing.assert_allclose(q, forecasts[model], atol=1e-10, rtol=0)
        y = data.log_ret.to_numpy()[positions, None]
        for period, mask in [("full", np.ones(len(x), bool)), ("GFC", forecasts.index.year<=2009),
                             ("post-GFC", forecasts.index.year>=2010)]:
            u = (y-q)[mask]
            for a, loss, hits in zip(A, np.maximum(A*u, (A-1)*u).mean(axis=0), (u<0).sum(axis=0)):
                rows.append(dict(k=k, period=period, alpha=a, n=mask.sum(), hits=hits, loss=loss))
    results = pd.DataFrame(rows)
    results = results.merge(results.loc[results.k==1, ["period","alpha","loss"]].rename(columns={"loss":"daily_loss"}),
                            on=["period","alpha"], validate="many_to_one")
    results["change_vs_daily_pct"] = 100*(results.loss/results.daily_loss-1)
    results.to_csv(OUT/"har_refresh_sensitivity.csv", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(ROOT/"results/data/spy_data.csv", index_col=0, parse_dates=True)
    f = pd.read_csv(FORMAL/"combined_forecasts_W1000.csv", header=[0,1], index_col=0, parse_dates=True)
    positions = d.index.get_indexer(f.index)
    assert len(f)==2618 and (np.diff(positions)==1).all() and positions.min()>=1005
    range_check(np.sqrt(d.rv5.to_numpy()), positions, f, d.log_ret)
    har_refresh(d, positions, f)
    fit = pd.read_csv(ROOT/"results/neural/formal/fit_log.csv")
    assert len(fit)==2500 and not fit.duplicated(["model","seed","target_start"]).any()
    fit.groupby("model").fit_seconds.agg(["count","sum","median","mean"]).to_csv(OUT/"fit_timings.csv")


if __name__ == "__main__":
    main()

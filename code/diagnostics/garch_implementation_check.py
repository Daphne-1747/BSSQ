"""Independently re-estimate each W=1,000 origin with arch==7.2.0."""
import os
for key in ["MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[key] = "1"
from pathlib import Path
import platform

import arch
import numpy as np
import pandas as pd
import scipy
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/diagnostics"
OUT.mkdir(parents=True, exist_ok=True)
ALPHAS = np.array([.01, .05, .10])


def main():
    data = pd.read_csv(ROOT / "results/data/spy_data.csv", index_col=0, parse_dates=True)
    folder = ROOT / "results/classical/W1000"
    frozen = pd.read_csv(folder / "forecasts_W1000.csv", header=[0,1], index_col=0, parse_dates=True)["GARCH-t"]
    params = pd.read_csv(folder / "garch_params_W1000.csv", index_col=0, parse_dates=True)
    assert params.index.equals(frozen.index) and len(params)==2618
    records = []
    for day, row in frozen.iterrows():
        i = data.index.get_loc(day)
        y = 100*data.log_ret.to_numpy()[i-1000:i]
        model = arch.arch_model(y, mean="Constant", vol="GARCH", p=1, q=1, dist="StudentsT", rescale=False)
        fit = model.fit(disp="off", options={"maxiter":1000, "ftol":1e-9})
        status = fit.convergence_flag
        if status:
            raise RuntimeError(f"arch fit returned {status} on {day}")
        p = fit.params
        variance = fit.forecast(horizon=1, reindex=False).variance.values[-1,0]
        q = (p["mu"] + np.sqrt(variance*(p["nu"]-2)/p["nu"])*t.ppf(ALPHAS,p["nu"]))/100
        for a, custom, candidate in zip(ALPHAS, row, q):
            records.append(dict(date=day, alpha=a, frozen=custom, independent=candidate,
                                difference_bp=(candidate-custom)*10000, custom_persistence=params.loc[day,"persistence"],
                                arch_persistence=p["alpha[1]"]+p["beta[1]"], arch_status=status))
    result = pd.DataFrame(records)
    result.to_csv(OUT/"garch_cross_implementation_dates.csv", index=False)
    result["absolute_bp"] = result.difference_bp.abs()
    result["custom_near_ceiling"] = result.custom_persistence>=.99989
    summary = result.groupby("alpha").agg(n=("absolute_bp","size"), mean_abs_bp=("absolute_bp","mean"),
                   mean_signed_bp=("difference_bp","mean"), max_abs_bp=("absolute_bp","max"),
                   median_abs_bp=("absolute_bp","median"))
    summary["max_abs_date"] = result.loc[result.groupby("alpha").absolute_bp.idxmax()].set_index("alpha").date
    summary.to_csv(OUT/"garch_cross_implementation_summary.csv")
    print(platform.python_version(), arch.__version__, np.__version__, pd.__version__, scipy.__version__)
    print(summary)


if __name__=="__main__":
    main()

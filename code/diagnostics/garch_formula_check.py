"""Check W=1,000 GARCH forecasts using the closed-form variance recursion and archived estimates."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/diagnostics"
OUT.mkdir(parents=True, exist_ok=True)
D = ROOT / 'results/classical/W1000'
raw = pd.read_csv(ROOT/'results/data/spy_data.csv',index_col=0).log_ret * 100
params = pd.read_csv(D/'garch_params_W1000.csv',index_col=0)
forecasts = pd.read_csv(D/'forecasts_W1000.csv',header=[0,1],index_col=0)['GARCH-t']
assert params.index.equals(forecasts.index)
weights = .94**np.arange(75)
rows = []
for day, p in params.iterrows():
    k = raw.index.get_loc(day)
    x = raw.iloc[k-1000:k].to_numpy()
    h0 = max(np.average((x[:75]-x.mean())**2, weights=weights),1e-8)
    # Unroll all 1,000 updates; final squared shock receives weight one.
    v = p.garch_b**1000*h0 + np.dot(p.garch_b**np.arange(999,-1,-1),
                                      p.omega_pct2+p.arch_a*(x-p.mu_pct)**2)
    q = (p.mu_pct + np.sqrt(v*(p.nu-2)/p.nu)*t.ppf([.01,.05,.10],p.nu))/100
    rows.append([day, abs(v-p.forecast_variance_pct2), *abs(q-forecasts.loc[day].to_numpy())])
out = pd.DataFrame(rows,columns=['date','variance_abs_error_pct2','q01_abs_error','q05_abs_error','q10_abs_error'])
# Numerical agreement to one millionth of a basis point in return units.
assert len(out)==2618 and out.iloc[:,2:].to_numpy().max()<1e-10
out.to_csv(OUT/'garch_formula_check.csv',index=False)
print(out.iloc[:,1:].max())

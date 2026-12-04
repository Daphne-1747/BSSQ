"""Rebuild v5 backtests from frozen daily predictions; run from any working directory."""
import argparse
from pathlib import Path
import sys
import warnings
import numpy as np
import pandas as pd
from scipy.stats import chi2
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/evaluation"
sys.path.insert(0, str(ROOT / 'code/backtesting'))
from evaluation import backtest, validate_inputs

PRIMARY = ('HS', 'GARCH-t', 'HAR-DWM-21d', 'MLP-QR', 'LSTM-L5')

def dq_test(actual_returns, var_forecasts, alpha, lags=2):
    """Out-of-sample joint DQ, Engle & Manganelli (2004), Theorem 5."""
    y, q = validate_inputs(actual_returns, var_forecasts, alpha)
    if not isinstance(lags, int) or lags < 1 or len(y)-lags <= lags+1:
        raise ValueError('Insufficient observations or invalid lag order')
    hit = (y < q).astype(float) - alpha
    target = hit[lags:]
    X = np.column_stack([np.ones(len(target))] +
                        [hit[lags-j:len(hit)-j] for j in range(1,lags+1)])
    result = dict(dq_n=len(target), dq_hits=int(sum(target>0)), df=X.shape[1],
                  condition=np.linalg.cond(X), dq=np.nan, dq_p=np.nan, warning='')
    if np.linalg.matrix_rank(X) < X.shape[1] or result['condition'] > 1e8:
        result['warning'] = 'Singular or poorly conditioned design'
        warnings.warn(result['warning'])
        return result
    basis, _ = np.linalg.qr(X)
    projection = basis.T @ target
    stat = float(projection @ projection / (alpha*(1-alpha)))
    result.update(dq=stat, dq_p=chi2.sf(stat, X.shape[1]))
    return result

def validate_statistic():
    rng = np.random.default_rng(52)
    for h,a in [(np.array([0,1,0,0,1,1,0,1]),.25),
                (rng.binomial(1,.05,3000),.05),
                (np.repeat([0,1]*50,10),.5)]:
        r = dq_test(-h, np.zeros(len(h)), a)
        z=h-a
        X=np.column_stack((np.ones(len(h)-2),z[1:-1],z[:-2]))
        v=X.T@z[2:]
        expected=v@np.linalg.solve(X.T@X,v)/(a*(1-a))
        np.testing.assert_allclose([r['dq'],r['dq_p']], [expected,chi2.sf(expected,3)],atol=1e-12)
    assert r['dq_p'] < 1e-10
    with warnings.catch_warnings(record=True) as w:
        assert np.isnan(dq_test(np.zeros(30),np.zeros(30),.01)['dq']) and w

def main(verify=False):
    validate_statistic()
    data=pd.read_csv(OUT/'plotting_data/daily_forecasts_hits_losses.csv.gz',parse_dates=['date'])
    prior=pd.read_csv(OUT/'full_sample_performance_table.csv').set_index(['model','alpha'])
    rows=[]
    for key,g in data.groupby(['model','alpha'],sort=False):
        g=g.set_index('date')
        y,q=g.realized_return,g.forecast_quantile
        if not rows:
            common=y
        pd.testing.assert_series_equal(y,common)
        model,a=key
        np.testing.assert_array_equal(y<q,g.hit)
        b=backtest(y,q,a)
        old=prior.loc[key]
        np.testing.assert_allclose([b['N'], b['hits'],b['mean_pinball'],b['p_uc'],b['p_cc']],
                                   [old.n,old.actual_hits,old.mean_pinball,old.uc_p,old.cc_p],atol=1e-12)
        rows.append(dict(model=model,alpha=a,n=b['N'],actual_hits=b['hits'],expected_hits=b['expected'],
                         violation_rate=b['rate'],uc_p=b['p_uc'],cc_p=b['p_cc'],loss_x10000=b['mean_pinball']*10000,
                         primary=model in PRIMARY,**dq_test(y,q,a)))
    result=pd.DataFrame(rows)
    assert len(result)==30 and result.primary.sum()==15 and len(common)==2618
    p=result.loc[result.primary,'dq_p']
    adj=multipletests(p,method='holm')[1]
    result.loc[result.primary,'dq_holm']=adj
    primary_tests = result.loc[result.primary].set_index(["model", "alpha"], verify_integrity=True)
    ranked_p = primary_tests["dq_p"].sort_values(kind="stable")
    remaining_tests = np.arange(len(ranked_p), 0, -1)
    expected_holm = (ranked_p * remaining_tests).cummax().clip(upper=1)
    for (model, alpha), expected in expected_holm.items():
        np.testing.assert_equal(primary_tests.at[(model, alpha), "dq_holm"], expected,
                                err_msg=f"Holm adjustment mismatch for {model} at alpha={alpha}")
    output = OUT / "dq_results_v5.csv"
    if verify:
        saved = pd.read_csv(output, keep_default_na=False, na_values={"dq_holm": [""]},
                            float_precision="round_trip")
        keys = ["model", "alpha"]
        pd.testing.assert_frame_equal(result.set_index(keys).sort_index(),
                                      saved.set_index(keys).sort_index(), check_exact=False,
                                      rtol=1e-11, atol=1e-12)
        print(f"All {len(result)} model/tail rows match {output.name}.")
    else:
        result.to_csv(output, index=False)
    print(result[['model','alpha','dq_p','dq_holm']].to_string(index=False))

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true",
                        help="compare all rebuilt rows with the saved V5 table without writing")
    main(verify=parser.parse_args().verify)

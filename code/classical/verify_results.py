"""Independent spot checks of stored forecasts, with exact LP and numerical gradients."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize._numdiff import approx_derivative
from scipy.stats import t
import sys
ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'results/classical'
sys.path.append(str(ROOT / 'code/backtesting'))
from evaluation import backtest_table, main_table, PERIODS
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('classical',P/'02_classical_models.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
d,X,idx=m.load_data(ROOT/'results/data/spy_data.csv'); r=d.log_ret.to_numpy(); xx=X.to_numpy(); combined=[]; crossing=[]
for w in [500,1000,1500,2000]:
    window_dir = RESULTS / f'W{w}'
    raw=pd.read_csv(window_dir/f'raw_forecasts_W{w}.csv',header=[0,1],index_col=0,parse_dates=True)
    raw.columns=pd.MultiIndex.from_tuples([(a,float(b)) for a,b in raw.columns]); assert raw.index.equals(idx)
    pred=raw.copy(); coef=pd.read_csv(window_dir/f'qr_coefficients_W{w}.csv'); gp=pd.read_csv(window_dir/f'garch_params_W{w}.csv'); assert len(gp)==len(idx)
    for mdl in m.MODELS:
        a=raw[mdl].to_numpy(); b=np.sort(a,axis=1); pred[mdl]=b
        if mdl.startswith('HAR'):
            for j,tau in enumerate(m.A):
                y=d.log_ret.loc[idx].to_numpy(); u=y-a[:,j]; v=y-b[:,j]
                crossing.append([w,mdl,tau,int((np.diff(a,axis=1)<0).any(axis=1).sum()),len(idx),np.maximum(tau*u,(tau-1)*u).mean(),np.maximum(tau*v,(tau-1)*v).mean()])
    for k in [0,101,500,1000,1500,2000,2617]:
        j=d.index.get_loc(idx[k]); train=r[j-w:j]*100; xtrain=xx[j-w-1:j-1]
        np.testing.assert_allclose(raw['HS'].iloc[k],np.quantile(train,m.A)/100,atol=1e-12)
        for mdl,p in [('HAR-D',2),('HAR-DW',3),('HAR-QR',4)]:
            for a in m.A:
                exact=m.qr_lp(xtrain[:,:p],train,a)
                row=coef[(coef.date==str(idx[k].date()))&(coef.model==mdl)&(coef.alpha==a)].iloc[0]
                beta=row[['intercept_pct','daily','weekly','monthly']].iloc[:p].to_numpy(float)
                np.testing.assert_allclose(m.qr_loss(xtrain[:,:p],train,beta,a),m.qr_loss(xtrain[:,:p],train,exact,a),atol=1e-6)
                np.testing.assert_allclose(raw[(mdl,a)].iloc[k],xx[j-1,:p]@beta/100,atol=1e-10)
        g=gp.iloc[k]; p=g.arch_a+g.garch_b; theta=np.array([g.mu_pct,np.log(g.omega_pct2),p,g.arch_a/p,g.nu]); wt=.94**np.arange(min(75,w)); wt/=wt.sum(); h0=max(wt@(train[:len(wt)]-train.mean())**2,1e-8)
        nll,grad=m.garch_obj(theta,train,h0)
        # Gradient at a safe interior point, independent finite difference.
        test=theta.copy(); test[2]=min(.98,max(.2,test[2])); test[3]=np.clip(test[3],.02,.98)
        np.testing.assert_allclose(m.garch_obj(test,train,h0)[1],approx_derivative(lambda x:m.garch_obj(x,train,h0)[0],test).ravel(),rtol=1e-4,atol=2e-6)
        h=h0; logl=[]
        for x in train:
            sd=np.sqrt(h)*np.sqrt((g.nu-2)/g.nu); logl.append(t.logpdf((x-g.mu_pct)/sd,g.nu)-np.log(sd)); h=g.omega_pct2+g.arch_a*(x-g.mu_pct)**2+g.garch_b*h
        np.testing.assert_allclose(nll,-np.mean(logl),atol=1e-9); np.testing.assert_allclose(h,g.forecast_variance_pct2,rtol=1e-8)
        np.testing.assert_allclose(raw['GARCH-t'].iloc[k],(g.mu_pct+np.sqrt(h)*np.sqrt((g.nu-2)/g.nu)*t.ppf(m.A,g.nu))/100,atol=1e-10)
    assert np.isfinite(pred.to_numpy()).all(); assert (np.diff(pred.to_numpy().reshape(-1,5,3),axis=2)>=0).all()
    bt=backtest_table(d.log_ret.loc[idx],{k:pred[k] for k in pred.columns},periods=PERIODS,enforce_design=True,expected_index=idx)
    table=main_table(bt,benchmark='HS').reset_index(); old=pd.read_csv(window_dir/f'main_table_W{w}.csv'); np.testing.assert_allclose(table.iloc[:,3:].to_numpy(),old.iloc[:,3:].to_numpy(),atol=1e-12)
    pred.index.name='date'
    saved = pd.read_csv(window_dir/f'forecasts_W{w}.csv', header=[0,1], index_col=0, parse_dates=True)
    saved.columns = pd.MultiIndex.from_tuples([(name,float(alpha)) for name,alpha in saved.columns])
    pd.testing.assert_frame_equal(pred,saved,rtol=1e-10,atol=1e-12)
    table.insert(0,'window',w); combined.append(table)
    print(f'W={w}: {len(idx)} aligned forecasts per model, exact LP audits, GARCH likelihood/gradient and backtest checks passed.')
pd.testing.assert_frame_equal(pd.concat(combined,ignore_index=True),
                              pd.read_csv(RESULTS/'all_results.csv'),rtol=1e-10,atol=1e-12)
crossing_table = pd.DataFrame(crossing,columns=['window','model','alpha','crossing_days','N','raw_loss','rearranged_loss'])
pd.testing.assert_frame_equal(crossing_table,pd.read_csv(RESULTS/'crossing_summary.csv'),rtol=1e-10,atol=1e-12)
print('PASS: 252 QR exact LP spot checks; 28 GARCH independent likelihood and gradient checks; all dates and backtests verified.')

#!/usr/bin/env python3
"""Fixed-window daily HS, GARCH(1,1)-t and HAR-QR, indexed by target date.
From the repository root: python code/run_experiment.py classical --workers 4
"""
import argparse, math, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.optimize import minimize, linprog
from scipy.special import gammaln, digamma
from scipy.stats import t as student_t
from numba import njit
# The runner also stages the frozen scripts in one directory for reproducibility.
import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / "backtesting"))
from evaluation import ALPHAS, WINDOWS, OOS_START, OOS_END, OOS_N, PERIODS, backtest_table, main_table, check_design
A=np.array(ALPHAS)
MODELS=['HS','GARCH-t','HAR-D','HAR-DW','HAR-QR']

@njit(cache=True)
def garch_core(r,mu,omega,a,b,nu,h0):
    h=h0; dh0=dh1=dh2=dh3=0.; loss=g0=g1=g2=g3=g4=0.; k=nu-2
    for x in r:
        e=x-mu; e2=e*e; ratio=e2/(k*h); den=k*h+e2
        loss+=.5*math.log(h)+.5*(nu+1)*math.log1p(ratio)
        gh=.5/h-.5*(nu+1)*e2/(h*den)
        g0+=gh*dh0-(nu+1)*e/den; g1+=gh*dh1; g2+=gh*dh2; g3+=gh*dh3
        g4+=.5*math.log1p(ratio)-.5*(nu+1)*e2/(k*den)
        dh0=-2*a*e+b*dh0; dh1=1+b*dh1; dh2=e2+b*dh2; dh3=h+b*dh3
        h=omega+a*e2+b*h
    return loss,np.array([g0,g1,g2,g3,g4]),h

def garch_obj(theta,r,h0):
    mu,lo,p,s,nu=theta; omega=np.exp(lo); a,b=p*s,p*(1-s)
    loss,g,_=garch_core(r,mu,omega,a,b,nu,h0); n=len(r)
    loss+=n*(gammaln(nu/2)-gammaln((nu+1)/2)+.5*np.log(np.pi*(nu-2)))
    g[4]+=n*(.5*digamma(nu/2)-.5*digamma((nu+1)/2)+.5/(nu-2))
    return loss/n,np.array([g[0],g[1]*omega,g[2]*s+g[3]*(1-s),p*(g[2]-g[3]),g[4]])/n

def fit_garch(r,warm=None,audit=False):
    """Percentage returns; fixed window-local variance backcast and standardized t innovations."""
    v=max(np.var(r),1e-8); wt=.94**np.arange(min(75,len(r))); wt/=wt.sum()
    h0=max(float(wt@(r[:len(wt)]-r.mean())**2),1e-8)
    bounds=[(None,None),(np.log(v*1e-8),np.log(v*10)),(0.,.9999),(0.,1.),(2.05,200.)]
    cold=np.array([r.mean(),np.log(v*.05),.95,.08/.95,8.]); alt=np.array([r.mean(),np.log(v*.15),.85,.15/.85,15.])
    starts=[cold,alt] if warm is None else [np.array([np.clip(x,l if l is not None else -np.inf,u if u is not None else np.inf) for x,(l,u) in zip(warm,bounds)])]
    if audit and warm is not None: starts += [cold,alt]
    results=[]
    for st in starts:
        res=minimize(garch_obj,st,args=(r,h0),jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':350,'ftol':1e-12,'gtol':1e-7,'maxls':40})
        if res.success and np.isfinite(res.fun): results.append(res)
    if not results:
        for st in [cold,alt]:
            res=minimize(garch_obj,st,args=(r,h0),jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':1000,'ftol':1e-11,'gtol':1e-6,'maxls':60})
            if res.success and np.isfinite(res.fun): results.append(res)
    if not results: raise RuntimeError('GARCH optimization failed; no imputation')
    res=min(results,key=lambda x:x.fun); mu,lo,p,s,nu=res.x; omega=np.exp(lo); a,b=p*s,p*(1-s)
    _,_,h=garch_core(r,mu,omega,a,b,nu,h0)
    q=(mu+np.sqrt(h)*np.sqrt((nu-2)/nu)*student_t.ppf(A,nu))/100
    return q,res.x,[mu,omega,a,b,nu,h,res.fun,int(res.nit),len(results),p]

@njit(cache=True)
def qr_active(X,y,tau,beta0,maxiter=200):
    """Vertex descent; certify subgradient at optimum; LP fallback for degeneracy."""
    n,p=X.shape; r=y-X@beta0; order=np.argsort(np.abs(r)); basis=np.empty(p,np.int64); orth=np.zeros((p,p)); k=0
    for i in order:
        v=X[i].copy()
        for j in range(k): v-=np.dot(v,orth[j])*orth[j]
        norm=np.sqrt(np.dot(v,v))
        if norm>1e-9:
            basis[k]=i; orth[k]=v/norm; k+=1
            if k==p: break
    if k<p: return beta0,False,0
    for it in range(maxiter):
        inv=np.linalg.inv(X[basis]); beta=inv@y[basis]; r=y-X@beta
        w=np.empty(n); is_basis=np.zeros(n,np.bool_)
        for j in basis: is_basis[j]=True
        for i in range(n):
            if is_basis[i]: w[i]=0.
            elif abs(r[i])<1e-10: return beta,False,it
            else: w[i]=tau if r[i]>0 else tau-1
        gv=(-(X.T@w))@inv; best=-1e-7; jbest=-1; sign=1.
        for j in range(p):
            dp=gv[j]+1-tau; dm=-gv[j]+tau
            if dp<best: best=dp; jbest=j; sign=1.
            if dm<best: best=dm; jbest=j; sign=-1.
        if jbest<0: return beta,True,it
        v=sign*inv[:,jbest]; z=X@v; ratio=np.inf; ib=-1
        for i in range(n):
            if not is_basis[i] and abs(z[i])>1e-12:
                t=r[i]/z[i]
                if t>1e-12 and t<ratio: ratio=t; ib=i
        if ib<0: return beta,False,it
        basis[jbest]=ib
    return beta0,False,maxiter

def qr_lp(X,y,tau):
    # Dual: max y'u subject to X'u=0 and tau-1<=u<=tau.
    res=linprog(-y,A_eq=X.T,b_eq=np.zeros(X.shape[1]),bounds=(tau-1,tau),method='highs-ds')
    if not res.success: raise RuntimeError(f'QR LP failed: {res.message}')
    return -res.eqlin.marginals

def qr_loss(X,y,b,tau):
    u=y-X@b; return np.maximum(tau*u,(tau-1)*u).sum()

def fit_qr(X,y,tau,warm=None,audit=False):
    if warm is None: warm=np.linalg.lstsq(X,y,rcond=None)[0]
    try: b,ok,it=qr_active(X,y,tau,warm)
    except np.linalg.LinAlgError: b,ok,it=warm,False,0
    gap=np.nan
    if not ok or audit:
        exact=qr_lp(X,y,tau)
        if ok:
            gap=abs(qr_loss(X,y,b,tau)-qr_loss(X,y,exact,tau))
            if gap>1e-6: raise RuntimeError(f'QR objective audit failed: {gap}')
        b=exact
    return b,not ok,it,gap

def load_data(path):
    df=pd.read_csv(path,index_col=0,parse_dates=True)
    if not df.index.is_unique or not df.index.is_monotonic_increasing or df.index.hasnans: raise ValueError('Invalid raw dates')
    if not np.isfinite(df[['log_ret','rv5','bv']].to_numpy()).all() or (df.rv5<=0).any(): raise ValueError('Invalid raw inputs')
    s=np.sqrt(df.rv5)*100
    X=pd.DataFrame({'const':1.,'daily':s,'weekly':s.rolling(5).mean(),'monthly':s.rolling(22).mean()},index=df.index)
    idx=df.loc[OOS_START:OOS_END].index
    assert len(idx)==OOS_N and idx[0]==pd.Timestamp(OOS_START) and idx[-1]==pd.Timestamp(OOS_END)
    return df,X,idx

def run_window(task):
    path,w,output,limit=task; df,X,idx=load_data(path); r=df.log_ret.to_numpy(); xx=X.to_numpy(); positions=df.index.get_indexer(idx)
    if limit: positions=positions[:limit]; idx=idx[:limit]
    forecasts=[]; raw=[]; diagnostics=[]; params=[]; coefs=[]; gb=None; qb={}
    for j,k in enumerate(positions):
        # Target k; origin k-1; exactly W known labels k-W,...,k-1.
        # HAR corresponding feature origins k-W-1,...,k-2, prediction feature k-1.
        train=np.ascontiguousarray(r[k-w:k]*100); xtrain=np.ascontiguousarray(xx[k-w-1:k-1]); xnew=xx[k-1]
        assert len(train)==w and len(xtrain)==w and np.isfinite(xtrain).all()
        hs=np.quantile(train,A,method='linear')/100
        g,gb,gd=fit_garch(train,gb,audit=(j%100==0)); params.append([idx[j],*gd]); values=[hs,g]; rawvalues=[hs,g]
        for model,p in [('HAR-D',2),('HAR-DW',3),('HAR-QR',4)]:
            qs=[]
            for tau in A:
                key=(model,tau); b,fall,it,gap=fit_qr(np.ascontiguousarray(xtrain[:,:p]),train,tau,qb.get(key),audit=(j%100==0))
                qb[key]=b; qs.append(float(xnew[:p]@b)/100); diagnostics.append([idx[j],model,tau,fall,it,gap]); coefs.append([idx[j],model,tau,*list(b),*([np.nan]*(4-p))])
            rawvalues.append(np.array(qs)); values.append(np.sort(qs))
        forecasts.append(np.concatenate(values)); raw.append(np.concatenate(rawvalues))
        if (j+1)%500==0: print(f'W={w}: {j+1}/{len(idx)}',flush=True)
    columns=pd.MultiIndex.from_product([MODELS,ALPHAS],names=['model','alpha'])
    pred=pd.DataFrame(forecasts,index=idx,columns=columns); orig=pd.DataFrame(raw,index=idx,columns=columns); pred.index.name=orig.index.name='date'; y=df.log_ret.loc[idx]
    if not limit: check_design(pred.index,df.loc[OOS_START:OOS_END].index)
    assert np.isfinite(pred.to_numpy()).all()
    bt=backtest_table(y,{key:pred[key] for key in pred.columns},periods=None if limit else PERIODS,enforce_design=True,expected_index=idx)
    out=Path(output); out.mkdir(parents=True,exist_ok=True)
    pred.to_csv(out/f'forecasts_W{w}.csv'); orig.to_csv(out/f'raw_forecasts_W{w}.csv'); bt.to_csv(out/f'backtests_W{w}.csv'); main_table(bt,benchmark='HS').to_csv(out/f'main_table_W{w}.csv')
    pd.DataFrame(params,columns=['date','mu_pct','omega_pct2','arch_a','garch_b','nu','forecast_variance_pct2','mean_nll','iterations','successful_starts','persistence']).to_csv(out/f'garch_params_W{w}.csv',index=False)
    pd.DataFrame(diagnostics,columns=['date','model','alpha','LP_fallback','active_iterations','LP_audit_objective_gap']).to_csv(out/f'qr_diagnostics_W{w}.csv',index=False)
    pd.DataFrame(coefs,columns=['date','model','alpha','intercept_pct','daily','weekly','monthly']).to_csv(out/f'qr_coefficients_W{w}.csv',index=False)
    print(f'W={w}: completed {len(idx)} dates',flush=True); return w

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='spy_data.csv'); p.add_argument('--output',default='results'); p.add_argument('--windows',nargs='+',type=int,default=[1000,500,1500,2000]); p.add_argument('--workers',type=int,default=1); p.add_argument('--limit',type=int,default=0,help='Smoke test only')
    args=p.parse_args(); start=time.time(); tasks=[(args.data,w,args.output,args.limit) for w in args.windows]
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool: list(pool.map(run_window,tasks))
    else:
        for task in tasks: run_window(task)
    tables=[]
    for w in args.windows:
        z=pd.read_csv(Path(args.output)/f'main_table_W{w}.csv'); z.insert(0,'window',w); tables.append(z)
    pd.concat(tables,ignore_index=True).to_csv(Path(args.output)/'all_results.csv',index=False); print(f'Elapsed {time.time()-start:.1f}s')
if __name__=='__main__': main()

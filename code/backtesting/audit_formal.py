"""Independent date/scaler/ensemble/backtest audit and cross-machine block comparison.
Run from the project root. A partial cache is never treated as a full OOS result.
"""
import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from evaluation import ALPHAS, PERIODS, backtest_table, main_table


def load_wide(path, levels):
    x=pd.read_csv(path,header=list(range(levels)),index_col=0,parse_dates=True)
    x.columns=pd.MultiIndex.from_tuples([tuple(c[:-1])+(float(c[-1]),) for c in x.columns])
    return x


def audit(root, data):
    design=json.loads((root/'design.json').read_text()); raw=pd.read_csv(data,index_col=0,parse_dates=True)
    assert raw.index.is_unique and raw.index.is_monotonic_increasing
    r=raw.log_ret; s=np.sqrt(raw.rv5); har=np.c_[s,s.rolling(5).mean(),s.rolling(22).mean()]
    idx=raw.loc[design['oos_start']:design['oos_end']].index; assert len(idx)==design['oos_N']==2618
    start=raw.index.get_loc(idx[0]); W=design['window']; step=design['step']; seeds=design['seeds']; models=design['models']; nb=math.ceil(len(idx)/step)
    expected={(m,seed,start+j*step) for m in models for seed in seeds for j in range(nb)}; records={}; rows=[]; fitrows=[]
    for p in sorted((root/'blocks').glob('*.json')):
        v=json.loads(p.read_text()); m=p.name.split('_')[0]; cfg=models[m]; seed=v['seed']; k=v['k']; stop=v['stop']; f=v['fit']; q=np.array(v['q'],float)
        key=(m,seed,k); assert key in expected and key not in records; assert v['config']==cfg and stop==min(k+step,start+len(idx))
        assert v['dates']==raw.index[k:stop].strftime('%Y-%m-%d').tolist(); assert q.shape==(stop-k,3) and np.isfinite(q).all() and (np.diff(q,axis=1)>=0).all()
        for field,i in [('train_start',k-W),('train_end',k-101),('validation_start',k-100),('validation_end',k-1),('refit_end',k-1)]: assert f[field]==str(raw.index[i].date()),(p,field)
        x=har[k-W-1:k-1] if cfg['model']=='MLP' else s.to_numpy()[k-W-cfg['lookback']:k-1,None]
        np.testing.assert_allclose(x.mean(0),f['scaler_mean'],rtol=1e-12); np.testing.assert_allclose(x.std(0),f['scaler_sd'],rtol=1e-12)
        assert len(v['refit_history'])==f['best_epoch'] and 1<=f['best_epoch']<=len(v['history'])<=cfg['max_epochs']; assert np.isfinite(np.asarray(v['history'],float)).all(); assert np.isfinite(np.array([z[:2] for z in v['refit_history']],float)).all()
        assert v['parameters']==(115 if cfg['model']=='MLP' else 451)
        records[key]=q; rows.extend({'date':dt,'model':m,'seed':seed,'q01':a,'q05':b,'q10':c} for dt,(a,b,c) in zip(v['dates'],q)); fitrows.append({'model':m,'seed':seed,'block':(k-start)//step,**f})
    d=pd.DataFrame(rows); d.to_csv(root/'audited_seed_predictions.csv',index=False); pd.DataFrame(fitrows).to_csv(root/'audited_fit_log.csv',index=False)
    h=load_wide(root/'har_dwm_21d_W1000_oos.csv',2); assert h.index.equals(idx) and np.isfinite(h.values).all() and (np.diff(h.values,axis=1)>=0).all()
    complete=len(records)==len(expected)
    if complete:
        p=load_wide(root/'combined_forecasts_W1000.csv',2); assert p.index.equals(idx); assert set(p.columns)=={(m,a) for m in ('HS','GARCH-t','HAR-QR','HAR-DWM-21d',*models) for a in ALPHAS}
        np.testing.assert_allclose(p[h.columns].values,h.values,rtol=0,atol=1e-14)
        for m in models:
            q=np.mean([np.concatenate([records[(m,seed,start+j*step)] for j in range(nb)]) for seed in seeds],axis=0); np.testing.assert_allclose(q,p[m].values,rtol=0,atol=1e-14)
        bt=backtest_table(r.loc[idx],{c:p[c] for c in p.columns},periods=PERIODS,enforce_design=True,expected_index=idx)
        t=main_table(bt,benchmark='HAR-DWM-21d'); saved=pd.read_csv(root/'main_table_W1000.csv',index_col=[0,1,2]); pd.testing.assert_frame_equal(t,saved,check_exact=False,rtol=1e-10,atol=1e-12)
    report={'completed_block_seed_tasks':len(records),'required_block_seed_tasks':len(expected),'full_OOS_complete':complete,'covered_unique_dates':int(d.date.nunique()),'forecast_vectors':len(d),'all_available_blocks_passed':True,'matched_HAR_dates':len(h)}
    (root/'audit_status.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2)); return records,design,h,r


def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='spy_data.csv'); p.add_argument('--reference',default='formal_final'); p.add_argument('--candidate'); a=p.parse_args()
    ref,rd,h,r=audit(Path(a.reference),a.data)
    if a.candidate:
        cand,cd,hc,_=audit(Path(a.candidate),a.data); assert rd==cd, 'Different frozen experiment manifests'; np.testing.assert_allclose(h.values,hc.values,rtol=1e-8,atol=1e-10)
        common=sorted(set(ref)&set(cand)); assert common, 'No common block forecasts'; rows=[]
        for m,seed,k in common:
            x,y=ref[(m,seed,k)],cand[(m,seed,k)]; delta=np.abs(x-y); actual=r.iloc[k:k+len(x)].to_numpy()[:,None]; rows.append({'model':m,'seed':seed,'target_start':str(r.index[k].date()),'max_abs_difference_bp':float(delta.max()*1e4),'mean_abs_difference_bp':float(delta.mean()*1e4),'hit_disagreements':int(np.sum((actual<x)!=(actual<y)))})
        t=pd.DataFrame(rows); t.to_csv(Path(a.candidate)/'cross_machine_comparison.csv',index=False); print(t.groupby('model').agg(blocks=('seed','count'),max_abs_difference_bp=('max_abs_difference_bp','max'),mean_abs_difference_bp=('mean_abs_difference_bp','mean'),hit_disagreements=('hit_disagreements','sum')).to_string()); print('Compare exact dates and design; report numerical differences rather than assuming bitwise identity.')
if __name__=='__main__': main()

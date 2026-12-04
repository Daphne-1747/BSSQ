"""Pre-OOS rolling validation; same protocol as formal forecasts. Resumable block files."""
import argparse, json, time, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from neural_common import *

def work(task):
    path,k,stop,cfg,seed,folder=task; configure_torch(); d=Data(path)
    name=f'{cfg.model}_L{cfg.lookback}_k{k}_s{seed}'; dest=Path(folder)/f'{name}.json'
    if dest.exists(): return name
    m,sc,info,h,hr=fit_block(d,k,cfg,seed); targets=np.arange(k,stop); q=predict(m,sc,d,targets,cfg)
    obj={'model':cfg.model,'lookback':cfg.lookback,'seed':seed,'k':k,'stop':stop,'dates':d.idx[targets].strftime('%Y-%m-%d').tolist(),'q':q.tolist(),'fit':info,'history':h,'refit_history':hr,'config':asdict(cfg)}
    tmp=dest.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,allow_nan=False)); tmp.replace(dest)
    return name

def har_reference(d,positions):
    """Same 21-day refitting schedule, full W, linear QR and rearrangement."""
    preds=[]
    for j in range(0,len(positions),STEP):
        k=positions[j]; targets=np.arange(k-W,k); x=np.c_[np.ones(W),d.inputs(targets,Config(model='MLP'))*100]; y=d.labels(targets); new=np.c_[np.ones(len(positions[j:j+STEP])),d.inputs(positions[j:j+STEP],Config(model='MLP'))*100]
        out=[]
        for a in A:
            res=linprog(-y,A_eq=x.T,b_eq=np.zeros(4),bounds=(a-1,a),method='highs-ds')
            if not res.success: raise RuntimeError(res.message)
            out.append(new@(-res.eqlin.marginals)/100)
        preds.append(np.sort(np.array(out).T,axis=1))
    return np.concatenate(preds)
def losses(y,q):
    u=y[:,None]-q; return np.maximum(A*u,(A-1)*u).mean(axis=0)
def summarize(d,pos,folder,out,lookbacks,seeds):
    rows=[]; detail=[]; predictions=[]; histories=[]
    ref=har_reference(d,pos); base=losses(d.r[pos],ref); assert np.all(base>0)
    pd.DataFrame(ref,index=d.idx[pos],columns=['q01','q05','q10']).to_csv(out/'validation_har.csv',index_label='date')
    for L in lookbacks:
        qs=[]
        for seed in seeds:
            blocks=[]
            for j in range(0,len(pos),STEP):
                k=int(pos[j]); p=Path(folder)/f'LSTM_L{L}_k{k}_s{seed}.json'
                if not p.exists(): raise RuntimeError(f'Missing validation fit {p}')
                v=json.loads(p.read_text()); expected=d.idx[pos[j:j+STEP]].strftime('%Y-%m-%d').tolist(); assert v['dates']==expected
                blocks.extend(v['q']); detail.append({'L':L,'seed':seed,'k':k,**v['fit']})
                for stage,key in [('early_stop','history'),('refit','refit_history')]:
                    histories.extend({'L':L,'seed':seed,'k':k,'stage':stage,'epoch':e,'train_loss':tr,'validation_loss':va} for e,tr,va in v[key])
            q=np.array(blocks); qs.append(q); lo=losses(d.r[pos],q)
            rows.append({'L':L,'seed':str(seed),**dict(zip(['loss_01','loss_05','loss_10'],lo)),'score':(lo/base).mean()})
            predictions.extend({'date':dt,'L':L,'seed':str(seed),'q01':a,'q05':b,'q10':c} for dt,(a,b,c) in zip(d.idx[pos],q))
        q=np.mean(qs,axis=0); lo=losses(d.r[pos],q); rows.append({'L':L,'seed':'ensemble',**dict(zip(['loss_01','loss_05','loss_10'],lo)),'score':(lo/base).mean()})
        predictions.extend({'date':dt,'L':L,'seed':'ensemble','q01':a,'q05':b,'q10':c} for dt,(a,b,c) in zip(d.idx[pos],q))
    tab=pd.DataFrame(rows); tab.to_csv(out/'validation_scores.csv',index=False); pd.DataFrame(detail).to_csv(out/'validation_fits.csv',index=False); pd.DataFrame(histories).to_csv(out/'validation_training_curves.csv',index=False); pd.DataFrame(predictions).to_csv(out/'validation_predictions.csv',index=False)
    ens=tab[tab.seed=='ensemble']; best=ens.score.min(); chosen=int(ens.loc[ens.score<=best*1.01,'L'].min())
    result={'selected_lookback':chosen,'minimum_score':float(best),'selection_rule':'shortest L within 1% of minimum ensemble relative pinball score','validation_start':str(d.idx[pos[0]].date()),'validation_end':str(d.idx[pos[-1]].date()),'N':len(pos),'seeds':list(seeds),'har_loss':base.tolist(),'window':W,'step':STEP,'config':asdict(Config()),'lookbacks':lookbacks}
    (out/'selection.json').write_text(json.dumps(result,indent=2)); print(ens.to_string(index=False)); print(json.dumps(result,indent=2),flush=True)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='spy_data.csv'); p.add_argument('--out',default='validation'); p.add_argument('--workers',type=int,default=4); p.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS)); p.add_argument('--lookbacks',nargs='+',type=int,default=list(LOOKBACKS)); p.add_argument('--start',default=VAL_START); p.add_argument('--end',default=VAL_END); p.add_argument('--max-blocks',type=int,default=0,help='Pilot only; do not use selection for formal forecasts'); a=p.parse_args()
    d=Data(a.data); pos=d.positions(a.start,a.end)
    if not len(pos) or pos[-1]>=d.oos[0]: raise ValueError('Validation must be strictly pre-OOS')
    if a.max_blocks: pos=pos[:a.max_blocks*STEP]
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); folder=out/'blocks'; folder.mkdir(exist_ok=True)
    design={'data_sha256':hashlib.sha256(Path(a.data).read_bytes()).hexdigest(),'start':str(d.idx[pos[0]].date()),'end':str(d.idx[pos[-1]].date()),'lookbacks':a.lookbacks,'seeds':a.seeds,'cfg':asdict(Config()),'step':STEP,'window':W}
    manifest=out/'design.json'
    if manifest.exists() and json.loads(manifest.read_text())!=design: raise ValueError('Resume design mismatch; choose a new output directory')
    manifest.write_text(json.dumps(design,indent=2))
    tasks=[(a.data,int(pos[j]),int(pos[min(j+STEP,len(pos))-1])+1,Config(lookback=L),seed,str(folder)) for j in range(0,len(pos),STEP) for L in a.lookbacks for seed in a.seeds]
    t=time.perf_counter(); print(f'{len(pos)} dates, {len(tasks)} block-seed fits (each includes refit)',flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i,_ in enumerate(pool.map(work,tasks),1):
            if i%10==0 or i==len(tasks): print(f'{i}/{len(tasks)} elapsed {time.perf_counter()-t:.1f}s',flush=True)
    summarize(d,pos,folder,out,a.lookbacks,a.seeds)
if __name__=='__main__': main()

"""Limited, pre-OOS sequential search. Never trains or evaluates an OOS model.
Stage 2: 5 architectures at L=10 and 22 (all 5 seeds, same 274 days).
Stage 3: compare two learning rates at the selected architecture and anchor L.
Stage 4: reconfirm four lookbacks with the selected architecture and LR.
Original validation artifacts are read-only and reused for identical configurations.
Resume is checked against data/code hashes and the full design.
"""
import argparse, hashlib, importlib, json, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
import pandas as pd
from neural_common import Config, Data, QuantileNet, fit_block, predict, configure_torch, W, STEP, SEEDS, LOOKBACKS, VAL_START, VAL_END, A
old=importlib.import_module('03_neural_validation')

@dataclass(frozen=True)
class SearchConfig(Config):
    layers:int=1

ARCHS=((1,8),(1,16),(1,32),(2,8),(2,16))
LRS=(.001,.0003)
TOL=.01

def cfg_id(cfg):
    return f'L{cfg.lookback}_D{cfg.layers}_H{cfg.hidden}_LR{cfg.lr:.4f}'

def params(cfg):
    h=cfg.hidden; return 4*h*(h+3)+(cfg.layers-1)*4*h*(2*h+2)+cfg.dense*(h+1)+3*(cfg.dense+1)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def json_write(p,obj):
    p=Path(p); tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda x: x.item() if isinstance(x,np.generic) else None)); tmp.replace(p)

def initialize(): configure_torch()

def work(task):
    data,k,stop,cfg,seed,dest=task; d=Data(data); m,sc,info,h,hr=fit_block(d,k,cfg,seed)
    q=predict(m,sc,d,np.arange(k,stop),cfg)
    obj={'model':cfg.model,'lookback':cfg.lookback,'seed':seed,'k':k,'stop':stop,'dates':d.idx[k:stop].strftime('%Y-%m-%d').tolist(),'q':q.tolist(),'fit':info,'history':h,'refit_history':hr,'config':asdict(cfg),'parameters':sum(p.numel() for p in m.parameters())}
    assert obj['parameters']==params(cfg)
    json_write(dest,obj)
    return str(dest)

class Experiment:
    def __init__(self,a):
        self.a=a; self.d=Data(a.data); self.pos=self.d.positions(VAL_START,VAL_END); self.idx=self.d.idx[self.pos]
        assert len(self.pos)==274 and self.pos[-1]<self.d.oos[0] and np.all(np.diff(self.pos)==1)
        self.original=Path(a.original); self.out=Path(a.out); self.out.mkdir(parents=True,exist_ok=True); self.blocks=self.out/'blocks'; self.blocks.mkdir(exist_ok=True)
        original=json.loads((self.original/'design.json').read_text()); self.orig_design=original
        expected={'data_sha256':sha(a.data),'start':str(self.idx[0].date()),'end':str(self.idx[-1].date()),'lookbacks':list(LOOKBACKS),'seeds':list(SEEDS),'cfg':asdict(Config()),'step':STEP,'window':W}
        if original!=expected: raise ValueError('Archived baseline design mismatch')
        self.base=old.losses(self.d.r[self.pos],old.har_reference(self.d,self.pos)); assert (self.base>0).all()
        saved=json.loads((self.original/'selection.json').read_text()); np.testing.assert_allclose(self.base,saved['har_loss'],rtol=1e-10,atol=1e-14)
        design={'original_design':original,'script_sha256':sha(__file__),'common_sha256':sha(Path(__file__).with_name('neural_common.py')),'evaluation_sha256':sha(Path(__file__).with_name('evaluation.py')),'architectures':[list(x) for x in ARCHS],'architecture_lookbacks':[10,22],'learning_rates':list(LRS),'lookbacks':list(LOOKBACKS),'tolerance':TOL,'seeds':list(SEEDS),'rule':'architecture: smallest parameter count within 1% of best score across anchors, then score and deterministic tie-break; anchor: lowest score for selected architecture; LR: minimum score at anchor, prefer .001 within 1%; final L: shortest within 1%; five-seed ensemble before score; no OOS results used'}
        m=self.out/'design.json'
        if m.exists() and json.loads(m.read_text())!=design: raise ValueError('Resume design mismatch; use a new folder')
        json_write(m,design)
        self.configs={}
    def path(self,cfg,k,seed):
        if cfg.layers==1 and cfg.hidden==8 and cfg.lr==.001:
            return self.original/'blocks'/f'LSTM_L{cfg.lookback}_k{k}_s{seed}.json'
        return self.blocks/f'{cfg_id(cfg)}_k{k}_s{seed}.json'
    def read(self,cfg,k,stop,seed):
        path=self.path(cfg,k,seed); v=json.loads(path.read_text()); c=v['config'].copy(); c.setdefault('layers',1)
        if c!=asdict(cfg) or v['k']!=k or v['stop']!=stop or v['seed']!=seed: raise ValueError(f'Config mismatch {path}')
        if v['dates']!=self.d.idx[k:stop].strftime('%Y-%m-%d').tolist(): raise ValueError(f'Date mismatch {path}')
        q=np.asarray(v['q'],float)
        if q.shape!=(stop-k,3) or not np.isfinite(q).all() or (np.diff(q,axis=1)<0).any(): raise ValueError(f'Bad quantiles {path}')
        t=np.arange(k-W,k); sc=self.d.scaler(t,cfg); np.testing.assert_allclose(v['fit']['scaler_mean'],sc.mean,rtol=1e-10,atol=1e-12); np.testing.assert_allclose(v['fit']['scaler_sd'],sc.sd,rtol=1e-10,atol=1e-12)
        if pd.Timestamp(v['fit']['refit_end'])!=self.d.idx[k-1]: raise ValueError('Training target boundary mismatch')
        return v,q
    def jobs(self,cfg):
        for j in range(0,len(self.pos),STEP):
            k=int(self.pos[j]); stop=int(self.pos[min(j+STEP,len(self.pos))-1])+1
            for seed in SEEDS: yield k,stop,seed
    def summarize(self,cfg):
        allq={s:[] for s in SEEDS}; fits=[]; histories=[]; predictions=[]; scores=[]
        for k,stop,seed in self.jobs(cfg):
            if not self.path(cfg,k,seed).exists(): return None
            v,q=self.read(cfg,k,stop,seed); allq[seed].extend(q); fits.append({'config':cfg_id(cfg),'seed':seed,'k':k,**v['fit']})
            for stage,key in [('early_stop','history'),('refit','refit_history')]:
                histories.extend({'config':cfg_id(cfg),'seed':seed,'k':k,'stage':stage,'epoch':e,'train_loss':tr,'validation_loss':va} for e,tr,va in v[key])
        row={'config':cfg_id(cfg),'L':cfg.lookback,'layers':cfg.layers,'hidden':cfg.hidden,'lr':cfg.lr,'parameters':params(cfg),'N':len(self.pos),'blocks':14,'seeds':5}
        def metrics(q):
            loss=old.losses(self.d.r[self.pos],q); hits=(self.d.r[self.pos,None]<q).sum(axis=0)
            return {**dict(zip(['loss_01','loss_05','loss_10'],loss)),**dict(zip(['hits_01','hits_05','hits_10'],hits)), 'score':float((loss/self.base).mean())}
        arrays=[]
        for seed,q in allq.items():
            q=np.array(q); assert q.shape==(len(self.pos),3); arrays.append(q); scores.append({**row,'seed':str(seed),**metrics(q)})
            predictions.extend({'config':cfg_id(cfg),'seed':str(seed),'date':str(dt.date()),'q01':a,'q05':b,'q10':c} for dt,(a,b,c) in zip(self.idx,q))
        q=np.mean(arrays,axis=0); m=metrics(q); scores.append({**row,'seed':'ensemble',**m}); predictions.extend({'config':cfg_id(cfg),'seed':'ensemble','date':str(dt.date()),'q01':a,'q05':b,'q10':c} for dt,(a,b,c) in zip(self.idx,q))
        summary={**row,**m,'seed_sd':float(np.std([r['score'] for r in scores[:-1]],ddof=1)), 'median_best_epoch':float(np.median([f['best_epoch'] for f in fits])), 'max_epoch_count':sum(f['selection_epochs']==cfg.max_epochs for f in fits),'median_fit_seconds':float(np.median([f['fit_seconds'] for f in fits]))}
        folder=self.out/'completed'/cfg_id(cfg); folder.mkdir(parents=True,exist_ok=True)
        for name,rows in [('seed_scores',scores),('fits',fits),('curves',histories),('predictions',predictions)]: pd.DataFrame(rows).to_csv(folder/f'{name}.csv',index=False)
        json_write(folder/'summary.json',summary)
        return summary
    def table(self,cfgs,name):
        rows=[]
        for cfg in cfgs:
            row=self.summarize(cfg)
            if row: rows.append(row)
        df=pd.DataFrame(rows); df.to_csv(self.out/f'{name}.csv',index=False); return df
    def run(self,cfgs,name):
        # Configurations are processed one by one; complete results can be inspected independently.
        with ProcessPoolExecutor(max_workers=self.a.workers,initializer=initialize) as pool:
            for cfg in cfgs:
                jobs=[]
                for k,stop,seed in self.jobs(cfg):
                    dest=self.path(cfg,k,seed)
                    if not dest.exists():
                        if dest.parent==self.original/'blocks': raise ValueError('Archived baseline block missing')
                        jobs.append((self.a.data,k,stop,cfg,seed,str(dest)))
                if jobs:
                    t=time.perf_counter(); futures=[pool.submit(work,x) for x in jobs]
                    for i,f in enumerate(as_completed(futures),1):
                        f.result()
                        if i%10==0 or i==len(jobs): print(f'{name} {cfg_id(cfg)} {i}/{len(jobs)} elapsed {time.perf_counter()-t:.1f}s',flush=True)
                row=self.summarize(cfg); print(f'{name} {cfg_id(cfg)} score={row["score"]:.8f}',flush=True)
                self.table(cfgs,name)
        return self.table(cfgs,name)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='spy_data.csv'); p.add_argument('--original',default='validation'); p.add_argument('--out',default='tuning'); p.add_argument('--workers',type=int,default=4); p.add_argument('--stage',choices=['architecture','all','status'],default='all'); a=p.parse_args()
    e=Experiment(a)
    # Baselines first, then both single-layer widths, then deeper candidates.
    cfgs=[SearchConfig(lookback=L,layers=layers,hidden=h) for layers,h in ARCHS for L in (10,22)]
    if a.stage=='status':
        df=e.table(cfgs,'architecture'); print(df.to_string(index=False)); print(f'{len(df)}/{len(cfgs)} architectures complete'); return
    tab=e.run(cfgs,'architecture'); assert len(tab)==10
    eligible=tab[tab.score<=tab.score.min()*(1+TOL)].sort_values(['parameters','score','layers','hidden','L']); chosen=eligible.iloc[0]; anchor=int(chosen.L); layers=int(chosen.layers); h=int(chosen.hidden)
    json_write(e.out/'architecture_selection.json',{'selected':chosen.to_dict(),'minimum_score':float(tab.score.min()),'rule':'smallest parameter count among rows within 1% of minimum score, then lowest score'})
    if a.stage=='architecture': return
    lrcfg=[SearchConfig(lookback=anchor,layers=layers,hidden=h,lr=lr) for lr in LRS]; tablr=e.run(lrcfg,'learning_rate'); best=tablr.score.min(); lr=.001 if float(tablr.loc[tablr.lr==.001,'score'].iloc[0])<=best*(1+TOL) else float(tablr.loc[tablr.score.idxmin(),'lr'])
    json_write(e.out/'learning_rate_selection.json',{'selected_lr':lr,'minimum_score':float(best),'anchor':anchor,'rule':'prefer original .001 within 1% of minimum score, otherwise minimum'})
    finalcfg=[SearchConfig(lookback=L,layers=layers,hidden=h,lr=lr) for L in LOOKBACKS]; final=e.run(finalcfg,'final_lookback'); selected_L=int(final.loc[final.score<=final.score.min()*(1+TOL),'L'].min()); cfg=SearchConfig(lookback=selected_L,layers=layers,hidden=h,lr=lr)
    json_write(e.out/'frozen_selection.json',{'config':asdict(cfg),'baseline':asdict(SearchConfig(lookback=5)),'validation_start':str(e.idx[0].date()),'validation_end':str(e.idx[-1].date()),'N':len(e.pos),'window':W,'step':STEP,'seeds':list(SEEDS),'architecture_selection':chosen.to_dict(),'learning_rate':lr,'final_min_score':float(final.score.min()),'selected_score':float(final.loc[final.L==selected_L,'score'].iloc[0]),'design_sha256':sha(e.out/'design.json'),'formal_oos_used':False})
    print('Selection frozen; no formal OOS training or scoring performed.',flush=True)
if __name__=='__main__': main()

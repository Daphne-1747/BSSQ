"""Frozen final OOS protocol. Dry run checks design without fitting/scoring OOS models.
Uses original training loop; matched HAR re-estimated on identical 21-day blocks.
"""
import argparse, hashlib, importlib, json, time
from pathlib import Path
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
from neural_common import Data, Config, W, STEP, SEEDS, OOS_N, OOS_START, OOS_END, ALPHAS, A, check_design
from evaluation import backtest_table, main_table, PERIODS
search=importlib.import_module('03b_hyperparameter_selection')
old=importlib.import_module('03_neural_validation')

def formal_work(task):
    data,k,stop,cfg,seed,dest=task
    from neural_common import fit_block,predict
    d=Data(data); m,sc,info,h,hr=fit_block(d,k,cfg,seed); q=predict(m,sc,d,np.arange(k,stop),cfg)
    expected=115 if cfg.model=='MLP' else search.params(cfg)
    assert sum(p.numel() for p in m.parameters())==expected
    search.json_write(dest,{'model':cfg.model,'lookback':cfg.lookback,'seed':seed,'k':k,'stop':stop,'dates':d.idx[k:stop].strftime('%Y-%m-%d').tolist(),'q':q.tolist(),'fit':info,'history':h,'refit_history':hr,'config':asdict(cfg),'parameters':expected})
    return dest

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='spy_data.csv'); p.add_argument('--selection',default='tuning/frozen_selection.json'); p.add_argument('--out',default='formal_final'); p.add_argument('--classical',default='classical_forecasts_W1000.csv'); p.add_argument('--workers',type=int,default=4); p.add_argument('--dry-run',action='store_true'); p.add_argument('--pilot-blocks',type=int,nargs='+',help='Zero-based block numbers; cache only, no full OOS inference'); a=p.parse_args()
    d=Data(a.data); selpath=Path(a.selection); sel=json.loads(selpath.read_text()); design_path=selpath.with_name('design.json'); design=json.loads(design_path.read_text())
    if sel['design_sha256']!=search.sha(design_path) or sel['formal_oos_used'] is not False: raise ValueError('Frozen historical selection mismatch')
    if design['original_design']['data_sha256']!=search.sha(a.data) or design['common_sha256']!=search.sha(Path(__file__).with_name('neural_common.py')) or design['script_sha256']!=search.sha(Path(__file__).with_name('03b_hyperparameter_selection.py')): raise ValueError('Data or code changed since selection')
    if sel['window']!=W or sel['step']!=STEP or sel['seeds']!=list(SEEDS) or sel['N']!=274 or pd.Timestamp(sel['validation_end'])>=d.idx[d.oos[0]]: raise ValueError('Invalid frozen protocol')
    chosen=search.SearchConfig(**sel['config']); base=search.SearchConfig(**sel['baseline'])
    cfgs={'MLP-QR':search.SearchConfig(model='MLP',lookback=22), 'LSTM-QR':chosen}
    for L in (5,10,22):
        c=search.SearchConfig(**{**asdict(chosen),'lookback':L})
        if c not in cfgs.values(): cfgs[f'LSTM-QR-L{L}']=c
    if base not in cfgs.values(): cfgs['LSTM-original']=base
    pos=d.oos; idx=d.idx[pos]; assert len(pos)==OOS_N and np.all(np.diff(pos)==1)
    cpath=Path(a.classical); c=pd.read_csv(cpath,header=[0,1],index_col=0,parse_dates=True); check_design(c.index,idx); c.columns=pd.MultiIndex.from_tuples([(m,float(alpha)) for m,alpha in c.columns],names=['model','alpha'])
    classical_names=('HS','GARCH-t','HAR-QR'); c=c.loc[:,[(m,alpha) for m in classical_names for alpha in ALPHAS]]
    if not np.isfinite(c.to_numpy()).all() or not c.columns.is_unique: raise ValueError('Invalid classical forecasts')
    out=Path(a.out); manifest={'frozen_selection_sha256':search.sha(selpath),'data_sha256':search.sha(a.data),'classical_sha256':search.sha(cpath),'formal_script_sha256':search.sha(__file__),'common_sha256':design['common_sha256'],'models':{m:asdict(v) for m,v in cfgs.items()},'oos_start':OOS_START,'oos_end':OOS_END,'oos_N':OOS_N,'window':W,'step':STEP,'seeds':list(SEEDS),'matched_benchmark':'HAR-DWM-21d'}
    nblocks=(len(pos)+STEP-1)//STEP; print(json.dumps({**manifest,'blocks':nblocks,'fit_tasks':nblocks*len(cfgs)*len(SEEDS),'dry_run':a.dry_run},indent=2),flush=True)
    if a.dry_run: return
    out.mkdir(parents=True,exist_ok=True); folder=out/'blocks'; folder.mkdir(exist_ok=True); mp=out/'design.json'
    if mp.exists() and json.loads(mp.read_text())!=manifest: raise ValueError('Resume manifest mismatch; use a new output folder')
    search.json_write(mp,manifest); tasks=[]
    # Compute the matched benchmark even for a bounded pilot run.
    har=old.har_reference(d,pos); h=pd.DataFrame(har,index=idx,columns=pd.MultiIndex.from_product([['HAR-DWM-21d'],ALPHAS],names=['model','alpha'])); h.to_csv(out/'har_dwm_21d_W1000_oos.csv',index_label='date')
    y=pd.Series(d.r[pos],index=idx); hb=pd.concat([c,h],axis=1)
    main_table(backtest_table(y,{k:hb[k] for k in hb.columns},periods=PERIODS,enforce_design=True,expected_index=idx),benchmark='HAR-DWM-21d').to_csv(out/'classical_matched_table.csv')
    requested=set(range(nblocks)) if a.pilot_blocks is None else set(a.pilot_blocks)
    if not requested or not requested.issubset(set(range(nblocks))): raise ValueError('Invalid pilot block numbers')
    def blockpath(name,cfg,k,seed): return folder/f'{name}_{search.cfg_id(cfg)}_k{k}_s{seed}.json'
    for name,cfg in cfgs.items():
        for j in range(0,len(pos),STEP):
            if j//STEP not in requested: continue
            k=int(pos[j]); stop=int(pos[min(j+STEP,len(pos))-1])+1
            for seed in SEEDS:
                dest=blockpath(name,cfg,k,seed)
                if not dest.exists(): tasks.append((a.data,k,stop,cfg,seed,str(dest)))
    t=time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers,initializer=search.initialize) as pool:
        for i,f in enumerate(as_completed([pool.submit(formal_work,x) for x in tasks]),1):
            f.result()
            if i%20==0 or i==len(tasks): print(f'{i}/{len(tasks)} new tasks, elapsed {time.perf_counter()-t:.1f}s',flush=True)
    if a.pilot_blocks is not None:
        print(f'Pilot cache saved for blocks {sorted(requested)}; full OOS tables not computed.',flush=True)
        return
    result={}; seed_results={}; logs=[]
    for name,cfg in cfgs.items():
        allq=[]
        for seed in SEEDS:
            chunks=[]
            for j in range(0,len(pos),STEP):
                k=int(pos[j]); stop=int(pos[min(j+STEP,len(pos))-1])+1; v=json.loads(blockpath(name,cfg,k,seed).read_text()); q=np.array(v['q'],float)
                if v['config']!=asdict(cfg) or v['seed']!=seed or v['k']!=k or v['stop']!=stop or v['dates']!=d.idx[k:stop].strftime('%Y-%m-%d').tolist() or q.shape!=(stop-k,3) or not np.isfinite(q).all() or (np.diff(q,axis=1)<0).any(): raise ValueError('Invalid saved forecast block')
                if pd.Timestamp(v['fit']['refit_end'])!=d.idx[k-1]: raise ValueError('Training label boundary mismatch')
                sc=d.scaler(np.arange(k-W,k),cfg); np.testing.assert_allclose(sc.mean,v['fit']['scaler_mean']); np.testing.assert_allclose(sc.sd,v['fit']['scaler_sd']); chunks.append(q); logs.append({'model':name,'seed':seed,'target_start':v['dates'][0],**v['fit']})
            q=np.concatenate(chunks); assert q.shape==(OOS_N,3); allq.append(q)
            for i,alpha in enumerate(ALPHAS): seed_results[(name,seed,alpha)]=q[:,i]
        q=np.mean(allq,axis=0)
        for i,alpha in enumerate(ALPHAS): result[(name,alpha)]=q[:,i]
    neural=pd.DataFrame(result,index=idx); neural.columns=pd.MultiIndex.from_tuples(neural.columns,names=['model','alpha']); neural.to_csv(out/'neural_forecasts_W1000.csv',index_label='date'); pd.DataFrame(seed_results,index=idx).to_csv(out/'seed_forecasts_W1000.csv',index_label='date'); pd.DataFrame(logs).to_csv(out/'fit_log.csv',index=False)
    pred=pd.concat([c,h,neural],axis=1); check_design(pred.index,idx); pred.to_csv(out/'combined_forecasts_W1000.csv',index_label='date'); y=pd.Series(d.r[pos],index=idx)
    bt=backtest_table(y,{k:pred[k] for k in pred.columns},periods=PERIODS,enforce_design=True,expected_index=idx); bt.to_csv(out/'backtests_W1000.csv'); main_table(bt,benchmark='HAR-DWM-21d').to_csv(out/'main_table_W1000.csv')
    print('Formal forecasts and backtests completed.',flush=True)
if __name__=='__main__': main()

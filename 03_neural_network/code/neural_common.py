"""Shared target-indexed, leakage-safe MLP/LSTM quantile forecasting."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import time, random
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from evaluation import ALPHAS, OOS_START, OOS_END, OOS_N, check_design
W=1000; STEP=21; SEEDS=(42,123,2026,3407,8888); LOOKBACKS=(5,10,22,44)
VAL_START='2007-01-01'; VAL_END='2008-02-04'; A=np.array(ALPHAS)
@dataclass(frozen=True)
class Config:
    model:str='LSTM'
    lookback:int=22
    hidden:int=8
    dense:int=8
    lr:float=.001
    batch:int=32
    max_epochs:int=100
    patience:int=10
    min_delta:float=.0001  # summed pinball in percentage-return units
    refit:bool=True

class Data:
    def __init__(self,path):
        d=pd.read_csv(path,index_col=0,parse_dates=True)
        if d.index.hasnans or not d.index.is_unique or not d.index.is_monotonic_increasing: raise ValueError('Invalid dates')
        if not np.isfinite(d[['log_ret','rv5']]).all().all() or (d.rv5<=0).any(): raise ValueError('Invalid data')
        self.idx=d.index; self.r=d.log_ret.to_numpy(); self.s=np.sqrt(d.rv5.to_numpy())
        s=pd.Series(self.s,index=self.idx)
        self.har=np.column_stack([s,s.rolling(5).mean(),s.rolling(22).mean()])
        self.oos=self.positions(OOS_START,OOS_END)
        if len(self.oos)!=OOS_N or self.idx[self.oos[0]]!=pd.Timestamp(OOS_START) or self.idx[self.oos[-1]]!=pd.Timestamp(OOS_END): raise ValueError('Unexpected OOS design')
    def positions(self,start,end):
        return np.flatnonzero((self.idx>=pd.Timestamp(start))&(self.idx<=pd.Timestamp(end)))
    def inputs(self,targets,cfg):
        targets=np.asarray(targets,dtype=int)
        if targets.ndim!=1 or not len(targets) or targets.max()>=len(self.idx): raise ValueError('Invalid target positions')
        if cfg.model=='MLP':
            if targets.min()<22: raise ValueError('Insufficient HAR history')
            return self.har[targets-1]
        if cfg.model!='LSTM' or cfg.lookback<1 or targets.min()<cfg.lookback: raise ValueError('Insufficient sequence history')
        return self.s[targets[:,None]-cfg.lookback+np.arange(cfg.lookback)[None,:]][:,:,None]
    def labels(self,targets): return self.r[np.asarray(targets)]*100.
    def scaler(self,targets,cfg):
        # Count each underlying RV day once, not once for every overlapping sequence.
        if cfg.model=='LSTM': x=self.s[targets[0]-cfg.lookback:targets[-1]][:,None]
        else: x=self.inputs(targets,cfg)
        return Scaler(x.mean(axis=0),x.std(axis=0))
@dataclass
class Scaler:
    mean:np.ndarray
    sd:np.ndarray
    def __post_init__(self):
        if not np.isfinite(self.mean).all() or not np.isfinite(self.sd).all() or (self.sd<=0).any(): raise ValueError('Invalid training scaler')
    def apply(self,x):
        a=(x-self.mean)/self.sd
        if not np.isfinite(a).all(): raise ValueError('Nonfinite scaled features')
        return torch.as_tensor(a,dtype=torch.float32)
class QuantileNet(nn.Module):
    def __init__(self,cfg,y_init):
        super().__init__(); self.cfg=cfg
        if cfg.model=='LSTM':
            self.lstm=nn.LSTM(1,cfg.hidden,num_layers=getattr(cfg, "layers", 1),batch_first=True)
            self.body=nn.Sequential(nn.Linear(cfg.hidden,cfg.dense),nn.ReLU())
        elif cfg.model=='MLP': self.body=nn.Sequential(nn.Linear(3,16),nn.ReLU())
        else: raise ValueError(cfg.model)
        self.head=nn.Linear(cfg.dense if cfg.model=='LSTM' else 16,3)
        # Training-only empirical quantiles initialize output location and gaps.
        a,b,c=np.quantile(y_init,A); gaps=np.maximum([b-a,c-b],1e-4)
        bias=np.r_[np.log(np.expm1(gaps)),c]
        with torch.no_grad():
            self.head.weight.mul_(.1); self.head.bias.copy_(torch.tensor(bias,dtype=torch.float32))
    def forward(self,x):
        if self.cfg.model=='LSTM':
            _,(h,_)=self.lstm(x) # independent sequences, zero initial states
            x=h[-1]
        z=self.head(self.body(x)); q10=z[:,2]; q05=q10-F.softplus(z[:,1]); q01=q05-F.softplus(z[:,0]); return torch.stack((q01,q05,q10),dim=1)
def loss_fn(q,y):
    u=y.reshape(-1,1)-q; a=q.new_tensor(ALPHAS)
    return torch.maximum(a*u,(a-1)*u).sum(dim=1).mean()
def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
def configure_torch():
    torch.set_num_threads(1)
    try: torch.set_num_interop_threads(1)
    except RuntimeError: pass
    torch.use_deterministic_algorithms(True)
def train(data,targets,cfg,seed,epochs,valid=None):
    seed_all(seed); scaler=data.scaler(targets,cfg); y_np=data.labels(targets)
    x=scaler.apply(data.inputs(targets,cfg)); y=torch.tensor(y_np,dtype=torch.float32)
    model=QuantileNet(cfg,y_np); opt=torch.optim.Adam(model.parameters(),lr=cfg.lr)
    gen=torch.Generator().manual_seed(seed+10000)
    if valid is not None:
        xv=scaler.apply(data.inputs(valid,cfg)); yv=torch.tensor(data.labels(valid),dtype=torch.float32)
    history=[]; best=float('inf'); best_epoch=0; stale=0; best_state=None
    for ep in range(1,epochs+1):
        model.train()
        for ii in torch.randperm(len(x),generator=gen).split(cfg.batch):
            opt.zero_grad(set_to_none=True); loss=loss_fn(model(x[ii]),y[ii])
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            tr=float(loss_fn(model(x),y)); va=float(loss_fn(model(xv),yv)) if valid is not None else None
        if not np.isfinite(tr) or (va is not None and not np.isfinite(va)): raise RuntimeError('Nonfinite evaluation loss')
        history.append((ep,tr,va))
        if valid is not None:
            if va < best-cfg.min_delta:
                best=va; best_epoch=ep; stale=0; best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
            else: stale+=1
            if stale>=cfg.patience: break
    if valid is not None: model.load_state_dict(best_state)
    else: best_epoch=epochs
    return model,scaler,best_epoch,history
def fit_block(data,k,cfg,seed):
    """Forecast target k: train labels [k-W,k), origins one day earlier."""
    start=time.perf_counter(); tr=np.arange(k-W,k-100); va=np.arange(k-100,k); alltr=np.arange(k-W,k)
    assert len(tr)==900 and len(va)==100 and alltr[-1]<k and tr[-1]<va[0]
    m,sc,ep,hist=train(data,tr,cfg,seed,cfg.max_epochs,va)
    selection_secs=time.perf_counter()-start
    if cfg.refit: m,sc,_,refit_hist=train(data,alltr,cfg,seed,ep)
    else: refit_hist=[]
    return m,sc,{'best_epoch':ep,'selection_epochs':len(hist),'selection_seconds':selection_secs,'fit_seconds':time.perf_counter()-start,'train_start':str(data.idx[tr[0]].date()),'train_end':str(data.idx[tr[-1]].date()),'validation_start':str(data.idx[va[0]].date()),'validation_end':str(data.idx[va[-1]].date()),'refit_end':str(data.idx[alltr[-1]].date()) if cfg.refit else None,'scaler_mean':sc.mean.tolist(),'scaler_sd':sc.sd.tolist()},hist,refit_hist
def predict(model,sc,data,targets,cfg):
    model.eval()
    with torch.no_grad(): q=model(sc.apply(data.inputs(targets,cfg))).numpy().astype(float)/100
    if not np.isfinite(q).all() or (np.diff(q,axis=1)<0).any(): raise RuntimeError('Invalid ordered quantiles')
    return q

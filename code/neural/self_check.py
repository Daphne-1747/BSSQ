"""Numerical and chronology checks. Fits only pre-OOS smoke-test blocks."""
from pathlib import Path
import argparse, json, copy, sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "code/backtesting"))
import numpy as np
import torch
from neural_common import *
from evaluation import pinball_loss, validate_inputs

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'results/data/spy_data.csv')
    parser.add_argument('--out', type=Path, default=Path('self_check.json'))
    args = parser.parse_args()
    configure_torch(); d=Data(args.data); k=int(d.oos[0]); v=int(d.positions(VAL_START,VAL_END)[0]); report={}
    assert d.idx[k]==pd.Timestamp('2008-02-05'); assert d.idx[k-1]==pd.Timestamp('2008-02-04')
    report['raw_N']=len(d.idx); report['oos_N']=len(d.oos); report['first_oos_target']=str(d.idx[k].date()); report['first_oos_origin']=str(d.idx[k-1].date())
    report['first_oos_training_labels']=[str(d.idx[k-W].date()),str(d.idx[k-1].date())]
    for L in LOOKBACKS:
        cfg=Config(lookback=L); t=np.arange(k-W,k); x=d.inputs(t,cfg)
        assert x.shape==(1000,L,1); np.testing.assert_array_equal(x[0,:,0],d.s[k-W-L:k-W]); np.testing.assert_array_equal(x[-1,:,0],d.s[k-1-L:k-1]); np.testing.assert_array_equal(d.inputs([k],cfg)[0,:,0],d.s[k-L:k]); np.testing.assert_array_equal(d.labels(t),d.r[t]*100)
        s=d.scaler(t[:900],cfg); raw=d.s[t[0]-L:t[899]]; assert abs(s.mean[0]-raw.mean())<1e-12 and abs(s.sd[0]-raw.std())<1e-12
        np.testing.assert_allclose(s.apply(raw[:,None]).numpy().mean(),0,atol=1e-6); np.testing.assert_allclose(s.apply(raw[:,None]).numpy().std(),1,atol=1e-6)
    seq=d.inputs([k],Config(lookback=22))[0,:,0]; np.testing.assert_allclose(d.inputs([k],Config(model='MLP'))[0],[seq[-1],seq[-5:].mean(),seq.mean()]); report['index_scaler_HAR_identity']='PASS'
    # Changing all data after the origin cannot alter the first forecast input or training scaler.
    altered=copy.deepcopy(d); altered.s[k:]*=100; altered.r[k:]+=100; altered.har[k:]*=100
    for cfg in [Config(),Config(model='MLP')]:
        t=np.arange(k-W,k); np.testing.assert_array_equal(d.inputs(t,cfg),altered.inputs(t,cfg)); np.testing.assert_array_equal(d.labels(t),altered.labels(t)); np.testing.assert_array_equal(d.inputs([k],cfg),altered.inputs([k],cfg)); np.testing.assert_array_equal(d.scaler(t,cfg).mean,altered.scaler(t,cfg).mean)
    report['future_mutation_invariance']='PASS'
    q=torch.tensor([[-4.,-2.,-1.],[-3.,-1.,-.5]],dtype=torch.float64); y=torch.tensor([-5.,.1],dtype=torch.float64)
    expected=sum(pinball_loss(y.numpy(),q[:,j].numpy(),a).mean() for j,a in enumerate(ALPHAS)); np.testing.assert_allclose(loss_fn(q,y).item(),expected,rtol=1e-12); report['pinball_vs_evaluation']='PASS'
    # Historical block only: MLP and LSTM actual training and batch independence.
    for cfg in [Config(model='MLP'),Config(lookback=22)]:
        m,sc,info,h,hr=fit_block(d,v,cfg,42); targets=np.arange(v,v+STEP); qp=predict(m,sc,d,targets,cfg); single=np.concatenate([predict(m,sc,d,[i],cfg) for i in targets]); np.testing.assert_allclose(qp,single,rtol=1e-5,atol=1e-8); assert (np.diff(qp,axis=1)>=0).all(); assert len(hr)==info['best_epoch']; assert pd.Timestamp(info['validation_end'])<d.idx[v]
        report[cfg.model]={'parameter_count':sum(p.numel() for p in m.parameters()),'best_epoch':info['best_epoch'],'selection_epochs':info['selection_epochs'],'fit_seconds':info['fit_seconds'],'first_train_loss':h[0][1],'last_train_loss':h[-1][1],'best_validation_loss':h[info['best_epoch']-1][2],'first_validation_loss':h[0][2],'ordered_and_batch_independent':'PASS','scaler_mean':info['scaler_mean'],'scaler_sd':info['scaler_sd']}
    # Date alignment rejection through the shared evaluation module.
    s=pd.Series(d.r[d.oos[:2]],index=d.idx[d.oos[:2]]); q=s.copy(); q.index=q.index+pd.Timedelta(days=1)
    try: validate_inputs(s,q,.01)
    except ValueError: report['misaligned_dates_rejected']='PASS'
    else: raise AssertionError('Misaligned dates accepted')
    report['torch_version']=torch.__version__; report['device']='CPU'; args.out.write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__=='__main__': main()

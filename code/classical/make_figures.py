"""Generate reproducible forecast and window-sensitivity figures from saved results."""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from model_names import display_name

P=ROOT/'results/classical'
cli=argparse.ArgumentParser(description=__doc__)
cli.add_argument('--out',type=Path,required=True,help='new figure directory')
out=cli.parse_args().out
out.mkdir(parents=True,exist_ok=False)
d=pd.read_csv(ROOT/'results/data/spy_data.csv',index_col=0,parse_dates=True)
f=pd.read_csv(P/'W1000/forecasts_W1000.csv',header=[0,1],index_col=0,parse_dates=True)
f.columns=pd.MultiIndex.from_tuples([(m,float(a)) for m,a in f.columns]); y=d.log_ret.loc[f.index]
for a in (.01,.05,.10):
    fig,ax=plt.subplots(figsize=(12,4.2)); ax.plot(y.index,y*100,color='.78',lw=.65,label='Realised return')
    for m in ['HS','GARCH-t','HAR-QR']:
        ax.plot(f.index,f[(m,a)]*100,lw=1,label=display_name(m))
    ax.axvspan(pd.Timestamp('2008-02-05'),pd.Timestamp('2009-12-31'),alpha=.07,color='grey'); ax.set(ylabel='Daily log return (%)',title=f'{a:.0%} one-day-ahead VaR | W = 1,000 | common OOS'); ax.legend(ncol=4,loc='lower right'); fig.tight_layout(); fig.savefig(out/f'var_W1000_{int(a*100):02d}.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4));
    for m in ['HS','GARCH-t','HAR-D','HAR-DW','HAR-QR']:
        ax.plot(y.index,((y<f[(m,a)]).astype(int)-a).cumsum(),label=display_name(m),lw=1.2)
    ax.axhline(0,color='.5',lw=.8); ax.set(ylabel='Cumulative hits minus expected hits',title=f'{a:.0%} VaR | cumulative excess violations | W = 1,000'); ax.legend(ncol=3); fig.tight_layout(); fig.savefig(out/f'hits_W1000_{int(a*100):02d}.png',dpi=180); plt.close(fig)
p=pd.read_csv(P/'all_results.csv')
for m in ['HS','GARCH-t','HAR-QR']:
    fig,ax=plt.subplots(figsize=(8,4));
    for period,g in p[(p.model==m)&(p.alpha==.01)].groupby('period'):
        g=g.sort_values('window'); ax.plot(g.window,g.Loss*10000,marker='o',label=period)
    ax.set(xticks=[500,1000,1500,2000],xlabel='Rolling window (trading days)',ylabel='Mean pinball loss (×10,000)',title=f'{display_name(m)} | 1% quantile loss by market period'); ax.legend(); fig.tight_layout(); fig.savefig(out/f'window_01_{m}.png',dpi=180); plt.close(fig)

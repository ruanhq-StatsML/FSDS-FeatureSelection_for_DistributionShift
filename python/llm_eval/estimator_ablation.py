"""Same sampling path, different fixed-proxy estimators (PAI vs residual LURE).

LURE is the levelled unbiased risk estimator of Farquhar et al. (2021).
With fixed proxy and residuals it gives a PPAT-style comparator, not a
reproduction of PPAT's learned acquisition or optimized control variate.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def lure_from_log(proxy_mean,residuals,probs,N):
    """Every deterministic budget, only using labels/probabilities already seen."""
    r=np.asarray(residuals,float);p=np.asarray(probs,float);t=np.arange(1,len(r)+1)
    if len(r)>N or not np.all(p>0):raise ValueError('invalid log')
    term=np.divide(r*(1/((N-t+1)*p)-1),N-t,out=np.zeros_like(r),where=t<N)
    return proxy_mean+(np.cumsum(r)+(N-t)*np.cumsum(term))/t


def lure_design_variance(pai_variance,N):
    """Recover mean per-step conditional V_t from mean PAI design variance.

    For each horizon k<N, deterministic weights on unbiased Z_t are
    a_{k,t}=N(N-k)/[k(N-t)(N-t+1)]. They sum to one. Martingale
    orthogonality gives variance sum a_{k,t}^2 E V_t.
    At k=N, the LURE estimator is exactly the census mean.
    """
    v=np.asarray(pai_variance,float); t=np.arange(1,len(v)+1)
    zvar=np.maximum(0,np.diff(np.r_[0.,v*t*t])); d=np.divide(1.,(N-t)*(N-t+1),out=np.zeros_like(v),where=t<N)
    return (N*(N-t)/t)**2*np.cumsum(d*d*zvar)


def analyze(root):
    root=Path(root);df=pd.read_csv(root/'trajectory.csv');rows=[]
    for (dataset,wave,method),g in df.groupby(['dataset','wave','method']):
        g=g.sort_values('step');n=int(g.N.iloc[0]);v=g.design_var.to_numpy()
        if method.endswith('Uniform-PPI'):continue  # SRS has its own exact variance
        L=lure_design_variance(v,n)
        for k,(a,b) in enumerate(zip(v,L),1):rows.append(dict(dataset=dataset,wave=wave,method=method,step=k,pai_design_variance=a,lure_design_variance=b))
    result=pd.DataFrame(rows);result.to_csv(root/'lure_design_curve.csv',index=False)
    end=int(result.step.max());s=result.groupby('method')[['pai_design_variance','lure_design_variance']].mean().rename(columns=lambda x:'integrated_'+x)
    q=result[result.step==end].groupby('method')[['pai_design_variance','lure_design_variance']].mean().rename(columns=lambda x:'terminal_'+x)
    s.join(q).reset_index().to_csv(root/'lure_summary.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+');a=p.parse_args()
    for root in a.paths:analyze(root)

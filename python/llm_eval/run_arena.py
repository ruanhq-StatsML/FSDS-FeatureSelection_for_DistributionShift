"""Actual human–judge pairs from Chen et al. (ICML 2026) public repository.

Time-ordered, fixed-Judge finite pools; no reproduction claim of Chen's i.i.d. study.
Only lengths, language, turns, code flag and position are used as metadata.
"""
import argparse
from pathlib import Path
from urllib.request import urlretrieve
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from ood_ppi import domain_ood_score
from trajectory_benchmark import qcut, fit_scores
from path_eval import evaluate_pool, write_results

COMMIT='632a89565883be25d94d38b7cd3ca78d62a491f4'
ROOT=f'https://raw.githubusercontent.com/yiqunchen/debias-llm-as-a-judge/{COMMIT}/data'
CLAUDE='claude-opus-4-20250514'
PAIRS={'flash':'gemini-2.5-flash','pro':'gemini-2.5-pro','qwen':'qwen3-235b-a22b-no-thinking'}
JUDGES=['gpt-4o-mini','gpt-5.2']


def fetch(path,remote):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():urlretrieve(f'{ROOT}/{remote}',path)
    return path


def load_pair(cache,pair):
    name=f'{CLAUDE}_vs_{PAIRS[pair]}'
    df=pd.read_parquet(fetch(cache/f'{name}.parquet',f'arena_subsets/{name}.parquet'))
    for judge in JUDGES:
        file=f'{name}_{judge}.json';j=pd.read_json(fetch(cache/file,f'judge_results/{file}'))
        merged=df.merge(j,on='id',how='inner',suffixes=('','_audit'),validate='one_to_one')
        assert (merged.model_a==merged.model_a_audit).all() and (merged.model_b==merged.model_b_audit).all() and (merged.winner==merged.human_winner).all()
        merged=merged[merged.judge_pick.isin(['A','B'])].copy();merged[judge]=(merged.judge_pick.eq('A')==merged.model_a.eq(CLAUDE)).astype(float)
        df=merged.drop(columns=['model_a_audit','model_b_audit','human_winner','judge_pick'])
    df=df[df.winner.isin(['model_a','model_b'])].sort_values(['timestamp','id']).reset_index(drop=True)
    y=(df.winner.eq('model_a')==df.model_a.eq(CLAUDE)).astype(float).to_numpy()
    def length(c,role):return sum(len(str(m.get('content') or '')) for m in c if m.get('role')==role)
    prompt=df.conversation_a.map(lambda c:length(c,'user')).to_numpy()
    a=df.conversation_a.map(lambda c:length(c,'assistant')).to_numpy();b=df.conversation_b.map(lambda c:length(c,'assistant')).to_numpy()
    ca=df.model_a.eq(CLAUDE).to_numpy();cl=np.where(ca,a,b);other=np.where(ca,b,a)
    x=np.c_[np.log1p(prompt),np.log1p(cl),np.log1p(other),np.log1p(cl)-np.log1p(other),df.conversation_a.map(len),df.is_code.astype(float),df.language.eq('en').astype(float),ca.astype(float)]
    return df,x,y


def calibrate_binary(f,y,new,shrink=4):
    """Historical fixed proxy g(f); not the adaptive-sampling EIF of Chen et al."""
    mu=np.array([(y[f==j].sum()+shrink*y.mean())/((f==j).sum()+shrink) for j in [0,1]])
    return mu[new.astype(int)]


ORDER_COL={'prompt_len':0,'claude_len':1,'other_len':2,'len_diff':3}


def reorder(df,X,y,order):
    """Optionally sort by a metadata axis, so the reference/target waves differ in covariates (real covariate shift)."""
    if order=='time':return df,X,y
    i=np.argsort(X[:,ORDER_COL[order]],kind='stable')
    return df.iloc[i].reset_index(drop=True),X[i],y[i]


def run(a):
    paths,reps,traces,diag=[],[],[],[]
    for pi,pair in enumerate(PAIRS):
        df,X,y=reorder(*load_pair(Path(a.data_dir),pair),a.order);N=len(y); ix=np.arange(N)
        ref,initial,*waves=np.split(ix,[int(.25*N),int(.5*N),int(.75*N)])
        d_hist,_,_=domain_ood_score(X[ref],X[initial],seed=a.seed+pi)
        domains=[domain_ood_score(X[ref],X[idx],seed=a.seed+pi+w) for w,idx in enumerate(waves,1)]
        for ji,judge in enumerate(JUDGES):
            f=df[judge].to_numpy(float);g=calibrate_binary(f[ref],y[ref],f); dataset=f'{pair}/{judge}'
            m=np.c_[X,f]; bases={}; history={}
            for prefix,proxy in [('',f),('Cal-',g)]:
                fit=RandomForestRegressor(n_estimators=60,min_samples_leaf=8,n_jobs=2,random_state=a.seed).fit(m[ref],(y[ref]-proxy[ref])**2)
                bases[prefix]=fit; risk=np.sqrt(np.maximum(fit.predict(m[initial]),.025**2));history[prefix]=([np.c_[risk,qcut(risk),d_hist]],[(y[initial]-proxy[initial])**2])
            for wave,(idx,(d,_,auc)) in enumerate(zip(waves,domains),1):
                meta=dict(dataset=dataset,wave=wave,N_source=N,pool_size=len(idx),initial_gold=len(ref)+len(initial),start=str(df.timestamp.iloc[idx[0]]),end=str(df.timestamp.iloc[idx[-1]]),domain_auc=auc,raw_judge_accuracy=np.mean(f[idx]==y[idx]),raw_proxy_mean=f[idx].mean(),cal_proxy_mean=g[idx].mean(),gold_mean=y[idx].mean(),ood_error_rho=spearmanr(d,(y[idx]-f[idx])**2).statistic)
                seed=int(np.random.SeedSequence([a.seed,pi,ji,wave]).generate_state(1)[0]);audit=np.random.default_rng(a.seed+pi*17+wave).choice(len(idx),min(25,len(idx)),replace=False)
                for prefix,proxy in [('',f),('Cal-',g)]:
                    risk=np.sqrt(np.maximum(bases[prefix].predict(m[idx]),.025**2)); F=np.c_[risk,qcut(risk),d];past_x,past_y=history[prefix];meta[prefix+'historical_risk_labels']=sum(map(len,past_y))
                    scores=fit_scores((np.vstack(past_x),np.concatenate(past_y)),F,a.seed);loss=(y[idx]-proxy[idx])**2
                    meta.update({prefix+k+'_risk_MSE':np.mean((v-loss)**2) for k,v in scores.items()})
                    methods={'Uniform-PPI':np.ones(len(idx)),'Uniform-PAI':np.ones(len(idx)),'QCut':np.sqrt(scores['QCut']),'QCut+OOD':np.sqrt(scores['QCut+OOD']),'Myopic-oracle':np.abs(y[idx]-proxy[idx])}
                    for k,v in methods.items():
                        p,r,tr=evaluate_pool(proxy[idx],y[idx],v,dataset=dataset,wave=wave,method=prefix+k,budget=a.budget,repeats=a.repeats,seed=seed,eps=a.eps,tol=a.tolerance,srs=k=='Uniform-PPI',trace_ids=idx)
                        paths.append(p);reps.append(r);traces.append(tr)
                    past_x.append(F[audit]);past_y.append(loss[audit])
                diag.append(meta)
            print('completed',dataset,flush=True)
    return write_results(paths,reps,traces,diag,a.out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data-dir',default='data/arena');p.add_argument('--out',default='results/arena');p.add_argument('--budget',type=int,default=50);p.add_argument('--repeats',type=int,default=200);p.add_argument('--seed',type=int,default=2026);p.add_argument('--eps',type=float,default=.25);p.add_argument('--order',choices=['time','prompt_len','claude_len','other_len','len_diff'],default='time');p.add_argument('--tolerance',type=float,default=.02);run(p.parse_args())

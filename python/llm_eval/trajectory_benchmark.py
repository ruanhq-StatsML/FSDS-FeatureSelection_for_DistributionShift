"""Walk-forward experiment: residual-risk quartile plus continuous OOD feature."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import spearmanr
from benchmark import DATASETS, prepare_pools
from active_path import audit_path


def qcut(score):
    return pd.qcut(pd.Series(score).rank(method='first'), 4, labels=False).to_numpy()


def fit_scores(history, target, seed):
    """Identical learner, training data and settings; only input columns differ."""
    X,y=history; scores={}
    for name,cols in {'Risk':[0], 'Risk+OOD':[0,2], 'QCut':[1], 'QCut+OOD':[1,2], 'OOD-only':[2]}.items():
        fit=RandomForestRegressor(n_estimators=60,min_samples_leaf=15,n_jobs=2,random_state=seed)
        fit.fit(X[:,cols],y); scores[name]=np.maximum(fit.predict(target[:,cols]),.025**2)
    return scores


def srs_path(f,y,B,rng):
    n=len(f); r=y-f; ids=rng.choice(n,B,replace=False); t=np.arange(1,B+1)
    z=r[ids]; avg=np.cumsum(z)/t; est=f.mean()+avg
    se=np.full(B,np.nan); se[1:]=np.sqrt(np.maximum(0,np.cumsum(z*z)[1:]-t[1:]*avg[1:]**2)/(t[1:]*(t[1:]-1))*(1-t[1:]/n))
    return dict(estimate=est,se=se,design_var=(1/t-1/n)*np.var(r,ddof=1),
                local_gap=np.full(B,np.nan),regret_contribution=np.full(B,np.nan),index=ids,probability=1/(n-t+1))


def run(args):
    path_rows,diag,trace=[],[],[]; B=args.budget; t=np.arange(1,B+1)
    for name in args.datasets:
        history_X,history_y=[],[]
        for info,f,sigma,ood,y,_,original in prepare_pools(name,Path(args.data_dir),4,600,args.seed,args.scenario,'accuracy',args.judge_drift):
            r=y-f; loss=r*r; wave=info['wave']; features=np.c_[sigma,qcut(sigma),ood]
            if history_X:
                hist=np.vstack(history_X),np.concatenate(history_y)
                models=fit_scores(hist,features,args.seed)
                weights={'Uniform-PAI':np.ones(len(f)), 'Historical-risk':sigma,
                         **{k:np.sqrt(v) for k,v in models.items()},'Myopic-oracle':np.abs(r)}
                metrics={'dataset':name,'wave':wave,'pool_size':len(f),'reference_labels':len(hist[1]),
                         'domain_auc':info['domain_auc'],'ood_residual_rho':spearmanr(ood,loss).statistic,
                         'mean_gold':y.mean(),'proxy_bias':(f-y).mean()}
                for k,v in models.items(): metrics[k+'_risk_MSE']=np.mean((v-loss)**2)
                diag.append(metrics)
                for method in ['Uniform-PPI',*weights]:
                    accum=[]
                    for rep in range(args.repeats):
                        rng=np.random.default_rng(args.seed+100003*rep+wave)
                        result=srs_path(f,y,B,rng) if method=='Uniform-PPI' else audit_path(f,weights[method],lambda i:y[i],B,rng,args.eps,offline_gold=y)
                        e=result['estimate']-y.mean(); se=result['se']; covered=np.where(np.isnan(se),np.nan,np.abs(e)<=1.95996398454*se)
                        accum.append(np.array([e,e*e,result['design_var'],covered,2*1.95996398454*se,result['local_gap'],result['regret_contribution']]))
                        if rep==0:
                            for j,i in enumerate(result['index']): trace.append(dict(dataset=name,wave=wave,method=method,step=j+1,row=int(original[i]),probability=result['probability'][j],ood=ood[i],group=features[i,1],estimate=result['estimate'][j],gold=y[i]))
                    arr=np.asarray(accum); count=np.sum(np.isfinite(arr),axis=0); avg=np.divide(np.nansum(arr,axis=0),count,out=np.full(count.shape,np.nan),where=count>0)
                    for j in range(B):
                        path_rows.append(dict(dataset=name,wave=wave,method=method,step=j+1,bias=avg[0,j],mse=avg[1,j],design_var=avg[2,j],coverage=avg[3,j],ci_width=avg[4,j],local_gap=avg[5,j],regret_contribution=avg[6,j]))
            # Shared reference budget, random audits from this wave only AFTER its evaluation.
            a=np.random.default_rng(args.seed+wave).choice(len(f),args.reference_audits,replace=False)
            history_X.append(features[a]); history_y.append(loss[a])
        print('completed',name,flush=True)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    p=pd.DataFrame(path_rows);p.to_csv(out/'trajectory.csv',index=False)
    pd.DataFrame(diag).to_csv(out/'risk_diagnostics.csv',index=False);pd.DataFrame(trace).to_csv(out/'sample_trace.csv',index=False)
    summary=[]
    for b in [x for x in (25,50,B) if x<=B]:
        for (name,method),df in p[p.step<=b].groupby(['dataset','method']):
            term=df[df.step==b];summary.append(dict(dataset=name,budget=b,method=method,imse=df.mse.mean(),integrated_variance=df.design_var.mean(),terminal_mse=term.mse.mean(),terminal_variance=term.design_var.mean(),coverage=term.coverage.mean(),ci_width=term.ci_width.mean(),integrated_local_regret=df.regret_contribution.mean()))
    ds=pd.DataFrame(summary).drop_duplicates(['dataset','budget','method']);ds.to_csv(out/'by_dataset.csv',index=False)
    macro=ds.groupby(['budget','method']).mean(numeric_only=True).reset_index();macro['RMSE']=np.sqrt(macro.terminal_mse);macro.to_csv(out/'summary.csv',index=False); print(macro.to_string(index=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data-dir',default='data');ap.add_argument('--out',default='results');ap.add_argument('--budget',type=int,default=100);ap.add_argument('--reference-audits',type=int,default=100);ap.add_argument('--repeats',type=int,default=50);ap.add_argument('--seed',type=int,default=2026);ap.add_argument('--eps',type=float,default=.25);ap.add_argument('--scenario',choices=['drift','iid'],default='drift');ap.add_argument('--judge-drift',type=float,default=0.);ap.add_argument('--datasets',nargs='+',choices=list(DATASETS),default=list(DATASETS));run(ap.parse_args())

"""Compare augmented FSDS scores, keeping the evaluation engine unchanged."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from benchmark import DATASETS, prepare_pools
from run_arena import PAIRS,JUDGES,load_pair,calibrate_binary,reorder
from ood_ppi import domain_ood_score
from trajectory_benchmark import qcut
from path_eval import evaluate_pool,write_results
from fsds_scores import domain_scores,historical_po_score

FEATURES=['risk','risk_group','legacy_rf','rf','mmd','mmd_loco','po','po_available']
ABLATIONS={'QCut':[1], 'QCut+LegacyRF':[1,2], 'QCut+RF':[1,3], 'QCut+MMD':[1,4],
           'QCut+MMD-LOCO':[1,4,5], 'QCut+PO':[1,6,7], 'QCut+FSDS':[1,3,4,5,6,7]}


def feature_matrix(risk,legacy,d,po):
    return np.c_[risk,qcut(risk),legacy,d['rf'],d['mmd'],d['mmd_loco'],po['po'],np.full(len(risk),po['po_available'])]


def fit_augmented(history, X, seed):
    h,L=history
    return {name:np.maximum(RandomForestRegressor(n_estimators=60,min_samples_leaf=15,n_jobs=2,random_state=seed)
                .fit(h[:,cols],L).predict(X[:,cols]),.025**2) for name,cols in ABLATIONS.items()}


class Replay:
    def __init__(self,args):self.args=args; self.paths=[];self.reps=[];self.traces=[];self.diag=[];self.attrs=[]

    def attribution(self,dataset,wave,d,names):
        self.attrs.extend(dict(dataset=dataset,wave=wave,feature=str(s),rf_vimp=v,mmd_loco_vimp=m)
                          for s,v,m in zip(names,d['rf_vimp'],d['mmd_vimp']))

    def evaluate(self,dataset,wave,f,y,X,history,d,po,seed,ids,prefix=''):
        a=self.args;loss=(y-f)**2;models=fit_augmented(history,X,a.seed)
        diag=dict(dataset=dataset,wave=wave,proxy='calibrated' if prefix else 'raw',pool_size=len(y),reference_labels=len(history[1]),
                  domain_auc=d['domain_auc'],mmd2_anchor=d['mmd2_anchor'],po_available=po['po_available'],po_overlap=po['po_overlap'],gold_mean=float(y.mean()))
        for j,k in enumerate(FEATURES[2:7],2):diag[k+'_error_rho']=spearmanr(X[:,j],loss).statistic if np.std(X[:,j])>0 and np.std(loss)>0 else np.nan
        for k,v in models.items():diag[k+'_risk_MSE']=np.mean((loss-v)**2)
        self.diag.append(diag)
        methods={'Uniform-PPI':np.ones(len(y)),'Uniform-PAI':np.ones(len(y)),**{k:np.sqrt(v) for k,v in models.items()},'Myopic-oracle':np.abs(y-f)}
        for k,v in methods.items():
            p,r,tr=evaluate_pool(f,y,v,dataset=dataset,wave=wave,method=prefix+k,budget=a.budget,repeats=a.repeats,seed=seed,eps=a.eps,tol=.02,srs=k=='Uniform-PPI',trace_ids=ids)
            self.paths.append(p);self.reps.append(r);self.traces.append(tr)

    def save(self,root):
        # Keep raw and calibrated diagnostic features aligned in a single row.
        # Prefix the calibrated columns so path_report can form paired gains.
        d=pd.DataFrame(self.diag);raw=d[d.proxy=='raw'].drop(columns='proxy').set_index(['dataset','wave']);cal=d[d.proxy=='calibrated'].drop(columns='proxy').set_index(['dataset','wave']).add_prefix('Cal-')
        merged=raw.join(cal,how='left').reset_index() if len(cal) else raw.reset_index()
        write_results(self.paths,self.reps,self.traces,merged.to_dict('records'),root)
        pd.DataFrame(self.attrs).to_csv(Path(root)/'feature_attribution.csv',index=False)
        for prefix in ('','Cal-'):
            for name in ABLATIONS:
                c0=prefix+'QCut_risk_MSE';c1=prefix+name+'_risk_MSE'
                if c0 in merged and c1 in merged and name!='QCut':merged[prefix+name+'_conditional_gain']=merged[c0]-merged[c1]
        merged.to_csv(Path(root)/'conditional_gain.csv',index=False)


def run_uci(a):
    r=Replay(a)
    for di,name in enumerate(a.datasets):
        pastX,pastL=[],[];prev_x=prev_l=None
        for info,f,sigma,legacy,y,_,ids,extra in prepare_pools(name,Path(a.data_dir),4,600,a.seed,a.scenario,'accuracy',a.judge_drift,include_fsds=True):
            w=info['wave'];X0,X1=extra['X_ref'],extra['X_new'];L=(y-f)**2
            d=domain_scores(X0,X1,a.seed+w,ntree=a.ntree,max_n=a.mmd_max_n)
            po=historical_po_score(extra['po_X_ref'],extra['po_L_ref'],prev_x,prev_l,X1,a.seed+w,ntree=a.ntree)
            X=feature_matrix(sigma,legacy,d,po);r.attribution(name,w,d,extra['feature_names'])
            if pastX:
                seed=int(np.random.SeedSequence([a.seed,di,w]).generate_state(1)[0]);r.evaluate(name,w,f,y,X,(np.vstack(pastX),np.concatenate(pastL)),d,po,seed,ids)
            # Shared historical SRS audits; update AFTER evaluating current pool.
            aud=np.random.default_rng(a.seed+w).choice(len(y),100,replace=False);prev_x,prev_l=X1[aud],L[aud];pastX.append(X[aud]);pastL.append(L[aud])
        print('completed',name,flush=True)
    r.save(a.out)


def run_arena(a):
    r=Replay(a);names=['prompt_len','claude_len','other_len','len_diff','turns','is_code','english','claude_first']
    for pi,pair in enumerate(PAIRS):
        df,X,y=reorder(*load_pair(Path(a.data_dir),pair),a.order);N=len(y);ref,initial,*waves=np.split(np.arange(N),[int(.25*N),int(.5*N),int(.75*N)])
        pools=[initial,*waves];domain=[]
        for w,idx in enumerate(pools):
            d=domain_scores(X[ref],X[idx],a.seed+pi+w,ntree=a.ntree,max_n=a.mmd_max_n);legacy,_,_=domain_ood_score(X[ref],X[idx],seed=a.seed+pi+w);domain.append((d,legacy));r.attribution(pair,w,d,names)
        for ji,judge in enumerate(JUDGES):
            f=df[judge].to_numpy(float);g=calibrate_binary(f[ref],y[ref],f);dataset=f'{pair}/{judge}';meta=np.c_[X,f]
            for prefix,proxy in [('',f),('Cal-',g)]:
                L=(y-proxy)**2;fit=RandomForestRegressor(n_estimators=60,min_samples_leaf=8,n_jobs=2,random_state=a.seed).fit(meta[ref],L[ref])
                pastX,pastL=[],[];prev_x=prev_l=None
                for w,(idx,(d,legacy)) in enumerate(zip(pools,domain)):
                    sigma=np.sqrt(np.maximum(fit.predict(meta[idx]),.025**2));po=historical_po_score(X[ref],L[ref],prev_x,prev_l,X[idx],a.seed+w,ntree=a.ntree)
                    F=feature_matrix(sigma,legacy,d,po)
                    if w:
                        seed=int(np.random.SeedSequence([a.seed,pi,ji,w]).generate_state(1)[0]);r.evaluate(dataset,w,proxy[idx],y[idx],F,(np.vstack(pastX),np.concatenate(pastL)),d,po,seed,idx,prefix=prefix)
                    aud=np.arange(len(idx)) if w==0 else np.random.default_rng(a.seed+pi*17+w).choice(len(idx),min(25,len(idx)),replace=False)
                    prev_x,prev_l=X[idx[aud]],L[idx[aud]];pastX.append(F[aud]);pastL.append(L[idx[aud]])
            print('completed',dataset,flush=True)
    r.save(a.out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--judge-drift',type=float,default=0.);p.add_argument('--order',default='time');p.add_argument('--source',choices=['uci','arena'],default='uci');p.add_argument('--data-dir');p.add_argument('--out');p.add_argument('--datasets',nargs='+',choices=list(DATASETS),default=list(DATASETS));p.add_argument('--budget',type=int);p.add_argument('--repeats',type=int,default=30);p.add_argument('--seed',type=int,default=2026);p.add_argument('--eps',type=float,default=.25);p.add_argument('--scenario',choices=['drift','iid'],default='drift');p.add_argument('--ntree',type=int,default=150);p.add_argument('--mmd-max-n',type=int,default=120);a=p.parse_args()
    a.budget=a.budget or (100 if a.source=='uci' else 50);a.data_dir=a.data_dir or f'data/{a.source}';a.out=a.out or f'results/{a.source}'
    (run_uci if a.source=='uci' else run_arena)(a)

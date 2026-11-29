"""Reusable evaluator for full audit trajectories; gold is offline only."""
from __future__ import annotations
import numpy as np
import pandas as pd
from active_path import audit_path
from trajectory_benchmark import srs_path


def evaluate_pool(f, gold, weights, *, dataset, wave, method, budget, repeats,
                  seed, eps=.25, tol=.02, srs=False, trace_ids=None):
    """Evaluate one fixed pool and proxy; method-independent offline gold access.

    Store paired replicate metrics at selected checkpoints plus the mean full path.
    Seed is shared across methods but differs by pool, giving common random numbers
    within each pool and independent audit randomization across pools.
    """
    N=len(f); theta=float(np.mean(gold)); t=np.arange(1,budget+1)
    checks=sorted(set([min(x,budget) for x in (1,5,10,25,50,budget)])); accum=[]; reps=[]; trace=[]
    for rep in range(repeats):
        rng=np.random.default_rng(seed+100003*rep)
        res=srs_path(f,gold,budget,rng) if srs else audit_path(f,weights,lambda i:gold[i],budget,rng,eps,offline_gold=gold)
        e=res['estimate']-theta; sq=e**2; v=res['design_var']; se=res['se']; hit=np.abs(e)<=tol
        coverage=np.where(np.isfinite(se),np.abs(e)<=1.95996398454*se,np.nan)
        local=res['local_gap']; contribution=res['regret_contribution']; seen=np.r_[0,np.cumsum((gold[res['index']]-f[res['index']])**2)]
        residual_mass=np.sum((gold-f)**2); capture=seen[1:]/residual_mass if residual_mass>0 else np.full(budget,np.nan)
        accum.append(np.array([e,sq,v,coverage,2*1.95996398454*se,local,contribution,hit,capture]))
        for k in checks:
            j=k-1; first=int(np.flatnonzero(hit[:k])[0]+1) if np.any(hit[:k]) else np.nan
            reps.append(dict(dataset=dataset,wave=wave,method=method,rep=rep,N=N,budget=k,estimate=res['estimate'][j],truth=theta,error=e[j],se=se[j],terminal_mse=sq[j],terminal_variance=v[j],imse=sq[:k].mean(),integrated_variance=v[:k].mean(),imse_after10=sq[9:k].mean() if k>=10 else np.nan,integrated_variance_after10=v[9:k].mean() if k>=10 else np.nan,covered=coverage[j],pointwise_width=2*1.95996398454*se[j],all_wald_covered=float(np.all(coverage[1:k]==1)) if k>1 else np.nan,tolerance_hit=hit[j],first_hit=first,integrated_local_regret=np.mean(contribution[:k]) if not srs else np.nan))
        if rep==0:
            ids=np.arange(N) if trace_ids is None else trace_ids
            for j,i in enumerate(res['index']): trace.append(dict(dataset=dataset,wave=wave,method=method,step=j+1,row=ids[i],probability=res['probability'][j],estimate=res['estimate'][j],proxy=f[i],gold=gold[i]))
    a=np.asarray(accum); n=np.sum(np.isfinite(a),axis=0); avg=np.divide(np.nansum(a,axis=0),n,out=np.full(n.shape,np.nan),where=n>0)
    path=pd.DataFrame(dict(dataset=dataset,wave=wave,method=method,N=N,step=t,bias=avg[0],mse=avg[1],design_var=avg[2],coverage=avg[3],ci_width=avg[4],local_gap=avg[5],regret_contribution=avg[6],tolerance_hit=avg[7],residual_capture=avg[8]))
    return path,pd.DataFrame(reps),pd.DataFrame(trace)


def paired_differences(reps, baseline, method):
    """Paired design-Monte-Carlo diagnostics, conditional on the observed pools.

    MC SE is not a population generalization CI. Independent pool seeds, fixed
    reference audits, identical target pools and common seeds within each pair.
    """
    cols=['imse','integrated_variance','terminal_mse','terminal_variance','coverage','pointwise_width','integrated_local_regret']
    x=reps.rename(columns={'covered':'coverage'}); idx=['dataset','wave','budget','rep']
    a=x[x.method==baseline].set_index(idx)[cols]; b=x[x.method==method].set_index(idx)[cols]
    d=(a-b).reset_index(); d['coverage']=-d['coverage']; out=[]
    for (dataset,wave,budget),g in d.groupby(['dataset','wave','budget']):
        for c in cols:
            z=g[c].dropna();out.append(dict(dataset=dataset,wave=wave,budget=budget,baseline=baseline,method=method,metric=c,delta=z.mean(),mc_se=z.std(ddof=1)/np.sqrt(len(z)) if len(z)>1 else np.nan))
    return pd.DataFrame(out)


def summarize(reps):
    metrics=['imse','integrated_variance','imse_after10','integrated_variance_after10','terminal_mse','terminal_variance','covered','pointwise_width','all_wald_covered','tolerance_hit','integrated_local_regret']
    pool=reps.groupby(['dataset','wave','budget','method'])[metrics].mean().reset_index()
    overall=pool.groupby(['budget','method'])[metrics].mean().reset_index();overall['terminal_RMSE']=np.sqrt(overall.terminal_mse)
    return pool,overall


def global_batch_summary(reps):
    """Dataset-level score over all target waves, equal B per wave.

    Weights are known pool sizes, not observed audit counts. Each policy's
    estimator is conditionally unbiased, independent pool seeds in this design.
    Do not use the variance sum for sample-dependent target weights or biased
    estimators. This is a fixed-panel global estimand, not future-population risk.
    """
    out=[]
    for (dataset,method,budget,rep),g in reps.groupby(['dataset','method','budget','rep']):
        w=g.N.to_numpy()/g.N.sum(); err=w@g.error.to_numpy(); v=(w*w)@g.terminal_variance.to_numpy(); se=np.sqrt((w*w)@(g.se.to_numpy()**2))
        out.append(dict(dataset=dataset,method=method,budget_per_wave=budget,rep=rep,total_audits=int(budget*len(g)),global_error=err,global_mse=err**2,global_design_variance=v,global_covered=float(abs(err)<=1.95996398454*se) if np.isfinite(se) else np.nan))
    p=pd.DataFrame(out);return p,p.groupby(['dataset','method','budget_per_wave','total_audits'])[['global_error','global_mse','global_design_variance','global_covered']].mean().reset_index()


def write_results(paths,reps,traces,diagnostics,out):
    from pathlib import Path
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    p=pd.concat(paths,ignore_index=True);r=pd.concat(reps,ignore_index=True);tr=pd.concat(traces,ignore_index=True)
    p.to_csv(out/'trajectory.csv',index=False);r.to_csv(out/'replicate_checkpoints.csv.gz',index=False,compression='gzip');tr.to_csv(out/'sample_trace.csv.gz',index=False,compression='gzip');pd.DataFrame(diagnostics).to_csv(out/'risk_diagnostics.csv',index=False)
    by,macro=summarize(r);by.to_csv(out/'by_pool.csv',index=False);macro.to_csv(out/'summary.csv',index=False)
    methods=sorted(r.method.unique())
    pairs=[('QCut',m) for m in methods if m.startswith('QCut+')]+[('Cal-QCut',m) for m in methods if m.startswith('Cal-QCut+')]+[('Risk','Risk+OOD'),('Uniform-PPI','Cal-Uniform-PPI')]
    deltas=[paired_differences(r,a,b) for a,b in pairs if a in r.method.unique() and b in r.method.unique()]
    if deltas:
        d=pd.concat(deltas,ignore_index=True);d.to_csv(out/'paired_by_pool.csv',index=False)
        # Independence here is only audit RNG across pools; fixed-pool MC SE.
        agg=d.groupby(['baseline','method','budget','metric']).agg(delta=('delta','mean'),mc_se=('mc_se',lambda s:np.sqrt(np.sum(s.dropna()**2))/len(s.dropna()) if len(s.dropna()) else np.nan),fraction_positive=('delta',lambda s:(s.dropna()>0).mean()),n_pools=('delta','count')).reset_index()
        agg.to_csv(out/'paired_summary.csv',index=False)
    g,gb=global_batch_summary(r);g.to_csv(out/'global_replicates.csv.gz',index=False,compression='gzip');gb.to_csv(out/'global_by_dataset.csv',index=False)
    print(macro[macro.budget==macro.budget.max()][['method','imse','integrated_variance','terminal_variance','covered','all_wald_covered']].to_string(index=False));return macro

"""Verify matched RF rankings from existing results. No model fitting."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import json
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parent
OUT=BASE/'results'
KEY=['panel','kind','level','rep','seed']
METRICS=['f1','auc','frac']
COMPARISONS=[('RF-MDI-300','RF-Shadow'),('RF-OOB-300','RF-Shadow'),
             ('RF-MDI-300','RF-MDI'),('RF-OOB-300','RF-OOB'),('RF-OOB-300','RF-MDI-300')]
def read(name):
    return pd.read_csv(OUT/(name+'.csv'),keep_default_na=False,na_values=[''],dtype={'level':str})
def matched():
    r=read('replicates')
    r=r.query('suite=="pools" and kind!="clean" and trees==150 and method in ["RF-MDI","RF-OOB"]').copy()
    b=read('tree_control')
    c=read('shadow_check').query('method=="RF-Shadow"').copy()
    assert set(b.method)=={'RF-MDI-300','RF-OOB-300'} and len(c)==2100
    meta=r[r.method=='RF-OOB'][KEY+['n','p','k']].copy()
    assert len(meta)==420*5 and meta.panel.nunique()==53
    assert not meta.duplicated(KEY).any() and (meta.seed==2451+7919*meta.rep).all()
    assert set(meta.rep)==set(range(5)) and meta.groupby(KEY[:3]).size().eq(5).all()
    assert meta.groupby(KEY[:3]).ngroups==420
    assert set(meta.kind)=={'mean','scale','shuffle','nonlinear'} and set(meta.level)=={'sparse','dense'}
    # Both auxiliary runners verify the input digest and ordered support against
    # these grid objects before scoring. Verify the keys and aggregate sizes here.
    for v in meta.itertuples():
        path=BASE/'grid'/f'pools_{v.panel}_{v.kind}_{v.level}_{v.rep:03}.json'
        d=json.loads(path.read_text())
        assert all(d[k]==getattr(v,k) for k in KEY+['n','p','k'])
        assert len(d['x_sha'])==64 and len(set(d['support']))==v.k
        assert 0<=min(d['support']) and max(d['support'])<v.p
    cols=KEY+['method','hits']+METRICS
    a=pd.concat([x[cols] for x in [r,b,c]],ignore_index=True)
    assert len(a)==5*2100 and not a.duplicated(KEY+['method']).any()
    assert a.groupby(KEY).size().eq(5).all()
    assert set(a.method)==set(sum(COMPARISONS,()))
    a=a.merge(meta,on=KEY,how='outer',validate='many_to_one',indicator=True)
    assert a._merge.eq('both').all()
    assert (a[METRICS].ge(0)&a[METRICS].le(1+1e-10)).all().all()
    assert np.allclose(a.f1,a.hits/a.k,atol=1e-9,rtol=0)
    a['f1']=a.hits/a.k
    return a
def summarize(a):
    rng=np.random.default_rng(40841)
    draws=rng.integers(0,5,(10000,5))
    out=[]
    for kind,level in [('all','all')]+[(k,l) for k in ('mean','scale','nonlinear','shuffle') for l in ('sparse','dense')]:
        g=a if kind=='all' else a[(a.kind==kind)&(a.level==level)]
        z=g.groupby(['rep','method'])[METRICS].mean().unstack('method').sort_index()
        assert z.shape==(5,15) and g.groupby('rep').size().nunique()==1
        for m,b in COMPARISONS:
            row=dict(kind=kind,level=level,settings=len(g)//25,seeds=5,method=m,comparator=b)
            for metric in METRICS:
                x=z[metric,m].to_numpy()
                y=z[metric,b].to_numpy()
                d=x-y
                row[metric]=x.mean()
                row[metric+'_ref']=y.mean()
                row[metric+'_diff']=d.mean()
                if metric=='f1':
                    row['lo'],row['hi']=np.quantile(d[draws].mean(1),[.025,.975])
                    row['positive_seeds']=int(np.sum(d>1.e-12))
            out.append(row)
    return pd.DataFrame(out)
def main():
    z=summarize(matched())
    z.to_csv(OUT/'match300.csv',index=False,float_format='%.10g')
    a=z[z.kind=='all']
    print(a.round(6).to_string(index=False))
    lines=['# Matched forest comparisons','',
      'Each method covers the same 420 perturbation settings on 53 fixed panels and the same five data seeds, yielding 2,100 paired evaluations per method. The checks use panel, perturbation, density, repetition and seed. Both auxiliary runners checked the input matrix digest and ordered support against the original run before fitting. All F1 values match the recorded hit counts divided by the number of selected coordinates.','',
      'Each setting receives equal weight. Differences are the first method minus the comparator. The 95% percentile intervals use 10,000 joint resamples of the five seed indices, with the panels held fixed. Five independent seed draws give limited precision.','',
      '| Method | Comparator | F1 | Comparator F1 | Difference | 95% interval |',
      '|---|---|---:|---:|---:|---:|']
    for v in a.itertuples():
        lines.append(f'| {v.method} | {v.comparator} | {v.f1:.4f} | {v.f1_ref:.4f} | {v.f1_diff:+.4f} | [{v.lo:+.4f}, {v.hi:+.4f}] |')
    lines += ['', 'The unmarked RF-OOB and RF-MDI rows use 150 trees. RF-Shadow and both 300-tree controls share the forest seed (data seed plus one), bootstrap draws and number of trees. Ties use the same random order. RF-Shadow ranks original columns by impurity importance in a forest that also sees independently permuted copies of each column. Subtracting the largest shadow importance shifts every original score by the same constant. Doubling the candidate set can change the number of columns considered per split. RF-MDI-300 is the closest control for shadow augmentation. RF-OOB-300 also changes the scoring rule.','',
      'The 150-tree forests use the unshifted data seed as their forest seed. The 300-versus-150 contrast therefore includes a change of random stream. It cannot isolate the effect of tree count. The accompanying CSV includes all eight perturbation-by-density strata, tie-averaged F1 (frac), and feature AUROC.']
    (OUT/'match300.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()

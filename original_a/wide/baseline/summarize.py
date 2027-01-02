"""Produce the main 20-replicate grid and a separate paired text extension."""
import os
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[name]='1'
import numpy as np,pandas as pd,json,sys
from pathlib import Path
from design import BASE,grid
from functools import lru_cache
EXTRA=[29,31,32,34,37,48,50,54,55,65]
BF={'null','spread','local','shuffle','drop','insert'}
@lru_cache(None)
def sample(n):
    return np.random.default_rng(2451000+n).integers(n,size=(10000,n))
def ci(values):
    a=np.asarray(values,float)
    return [a.mean(),*np.quantile(a[sample(len(a))].mean(axis=1),[.025,.975])]
def collect():
    rows=[];stamp={}
    for f in sorted((BASE/'raw').glob('*.json')):
        d=json.loads(f.read_text()); key=(d['idx'],d['rep'])
        assert grid()[key[0]][:6]==tuple(d[u] for u in ['source','kind','a','n','p','k'])
        assert d['trees']==150 and d['seed']==2451+d['rep']*7919
        assert stamp.setdefault(key,(d['support'],d['altered']))==(d['support'],d['altered'])
        for method,scores in d['scores'].items():
            row={key:d[key] for key in ['idx','source','kind','a','n','p','k','rep','seed']}
            row.update(method=method,altered_k=sum(a>0 for a in d['altered']),n_edited=sum(d['altered']),
                       split=d.get('split',np.nan) if method=='RF-OOB' else np.nan,
                       domain_auc=d.get('domain_auc',np.nan) if method=='RF-OOB' else np.nan)
            row.update({name:v for name,v in scores.items() if not isinstance(v,list)})
            assert set(d['support']).intersection(scores['top_ids'][:d['k']])=={j for j,r in zip(d['support'],scores['true_ranks']) if r<=d['k']}
            assert abs(row['hits']-row['f1']*row['k'])<1e-10
            assert 0<=row['auc']<=1 and row['hits']<=d['k']
            rows.append(row)
    df=pd.DataFrame(rows).sort_values(['idx','method','rep'])
    assert not df.duplicated(['idx','method','rep']).any()
    return df,stamp
def expected():
    out=set()
    for idx,(source,kind,a,n,p,k,mmd) in enumerate(grid()):
        names=['Welch','KS','RF-OOB','RF-MDI']
        if mmd or idx in EXTRA:names+=['MMD']
        if kind in BF:names+=['BF']
        for b in range(20):
            out.update((idx,b,name) for name in names)
    out.update((idx,b,name) for idx in [48,55] for b in range(20,100) for name in ['Welch','KS','RF-OOB','RF-MDI'])
    return out
def summarize(root,preview=False):
    root.mkdir(exist_ok=True)
    d,stamp=collect()
    actual=set(d[['idx','rep','method']].itertuples(index=False,name=None))
    target=expected()
    if not preview:assert actual==target,(len(actual),len(target),list(target-actual)[:8],list(actual-target)[:8])
    base=d[d.rep<20]
    def save(data,name):data.to_csv(root/name,index=False,float_format='%.9g')
    save(d,'replicates.csv')
    summary=[];diff=[]
    for (i,m),data in base.groupby(['idx','method']):
        s,t,a,n,p,k,_=grid()[i]
        row=dict(case=i,source=s,mechanism=t,strength=a,n_per_domain=n,p=p,k=k,method=m,reps=len(data))
        for key in ['hits','f1','auc']:
            row[key],row[key+'_lo'],row[key+'_hi']=ci(data[key])
        for key in ['top20','top50','anyhit','proxy_at_k','frac_f1','zeros','true_zero','split','domain_auc','altered_k','n_edited']:
            row[key]=data[key].mean()
        summary.append(row)
        if m!='RF-OOB':
            pair=base[(base.idx==i)&(base.method=='RF-OOB')].merge(data,on='rep')
            if len(pair):
                v=pair.hits_x-pair.hits_y
                mu,lo,hi=ci(v)
                diff.append(dict(case=i,reference=m,reps=len(v),rf_minus_reference=mu,lo=lo,hi=hi,wins=(v>0).sum(),ties=(v==0).sum(),losses=(v<0).sum()))
    table=pd.DataFrame(summary)
    save(table,'FSDS_Covariate_Grid.csv')
    save(pd.DataFrame(diff),'paired_methods.csv')
    pair_rows=[]
    for (i,j) in [(18,12),(47,41),(26,19),(55,48),(57,56),(28,27),(25,19),(54,48),(21,19),(50,48)]:
        for m in ['RF-OOB','RF-MDI','KS','Welch','MMD','BF']:
            change=d[(d.idx==i)&(d.method==m)];ctrl=d[(d.idx==j)&(d.method==m)]
            pair=change.merge(ctrl,on='rep')
            for b in pair.rep:
                assert stamp[(i,b)][0]==stamp[(j,b)][0]
            if m in ('Welch','KS','BF') and grid()[i][1]=='shuffle':
                assert np.array_equal(pair.hits_x.values,pair.hits_y.values)
                assert np.allclose(pair.auc_x,pair.auc_y,atol=.001)
            windows=[(0,20)]
            if i==55 and m not in ['MMD','BF']:windows+=[(20,100),(0,100)]
            for left,right in windows:
                z=pair[(pair.rep>=left)&(pair.rep<right)]
                if len(z)==0:continue
                delta=z.hits_x-z.hits_y
                mu,lo,hi=ci(delta)
                pair_rows.append(dict(case=i,control=j,method=m,start=left,stop=right,reps=len(z),shift=z.hits_x.mean(),
                   null=z.hits_y.mean(),net_hits=mu,lo=lo,hi=hi,net_auc=(z.auc_x-z.auc_y).mean(),shift_auc=z.auc_x.mean(),null_auc=z.auc_y.mean(),
                   wins=(delta>0).sum(),ties=(delta==0).sum(),losses=(delta<0).sum(),anyhit=z.anyhit_x.mean()))
    save(pd.DataFrame(pair_rows),'paired_null.csv')
    print('Methods x replicates:',len(actual),'of',len(target),'| primary cells x methods:',len(table),'| complete seeds:',base.groupby('rep').size().to_dict())
    print(table[table.case.isin([2,3,5,8,17,21,26,31,32,34,37,40,44,46,48,50,54,55,57,59,61,65,66,67,68,69])].pivot(index='case',columns='method',values='hits').round(2))
if __name__=='__main__':
    preview='--preview' in sys.argv
    summarize(BASE.parent/'quick' if preview else BASE/'results',preview)

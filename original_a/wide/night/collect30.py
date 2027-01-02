"""Read all committed paired archive/census records and validate roster completeness."""
import os,sys
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from collections import defaultdict,Counter
import repeat_archive as a, repeat_cross as c
import pandas as pd
out=here/'summaries'
out.mkdir(exist_ok=True)
def write(D,name):
    p=out/name;q=p.with_suffix('.tmp')
    D.to_csv(q,index=False,float_format='%.10g');q.replace(p)
def aggregate(df,cols,name,where):
    metrics=['f1','auc','frac','adjusted','precision10','hits','split','all_split','domain_auc']
    assert not df.duplicated(cols+['rep']).any()
    for k in metrics:df[k]=pd.to_numeric(df[k],errors='coerce')
    g=df.groupby(cols,dropna=False)
    res=g[metrics].mean();res['reps']=g.rep.nunique();res['f1_sd']=g.f1.std()
    assert res.reps.max()<=30
    x=res.reset_index()
    counts=x.groupby(where,dropna=False).reps.agg(['min','max'])
    assert counts['min'].eq(counts['max']).all()
    print(name,'trials',counts['min'].sum(),'method rows',len(df),'completed settings',(counts['min']==30).sum(),'/',len(counts),flush=True)
    write(x,name+'_means.csv')
    write(counts.reset_index()[where+['min']].rename(columns={'min':'paired_reps'}),name+'_status.csv')
def archive():
    jobs=a.plan()
    by_pool={key[1:4]:key for _,key,*_ in jobs if key[0]=='pools'}
    rows=list(a.table(a.RESULTS/'replicates.csv'))
    for kind,T in [('shadow_check',0),('tree_control',300)]:
        for d in a.table(a.RESULTS/(kind+'.csv')):
            key=by_pool[tuple(d[k] for k in a.IDENT[1:4])]
            d.update(dict(zip(a.IDENT,key)),trees=str(T));rows.append(d)
    for job in jobs:rows.extend(a.parse_results(job)[0])
    counters=Counter((a.metadata(d),int(d['rep'])) for d in rows)
    wanted={job[1]:len(job[4]) for job in jobs}
    assert all(wanted[key]==count for (key,r),count in counters.items())
    aggregate(pd.DataFrame(rows),a.IDENT+['method','trees'],'archive',a.IDENT)
def census():
    rows=[];h={};seen=defaultdict(set)
    for rec in c.records(complete_only=True,with_zero=True):
        task=tuple(rec[k] for k in ('source','panel','density','rep'))
        assert rec['seed']==2451+7919*task[-1]
        if task in h:assert h[task]==(rec['sha'],rec['support'])
        h[task]=rec['sha'],rec['support']
        mode=rec['mode'];assert mode not in seen[task];seen[task].add(mode)
        assert len(rec['results'])==c.COUNTS[c.MODES.index(mode)]
        arm=mode if mode in ['index','fixed'] else 'X'
        for r in rec['results']:
            x={k:rec[k] for k in ('source','panel','density','rep','seed','n','p','k')}
            x.update(r);x['arm']=arm
            if x['method']=='MMD':x['method']='MMD-LOCO'
            rows.append(x)
    assert all(set(c.MODES)==v for v in seen.values())
    cols=['source','panel','density','n','p','k']
    aggregate(pd.DataFrame(rows),cols+['arm','method'],'census',cols)
if __name__=='__main__':
    archive()
    census()

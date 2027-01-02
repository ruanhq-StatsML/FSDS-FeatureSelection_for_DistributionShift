"""Check aligned core results and give per-setting uncertainty on common seeds."""
import csv,sqlite3,zlib
import numpy as np
from scipy.stats import t
from progress import METHODS, FIELDS, L, ROOT, BASE, Z, emitcsv, readrows
from contextlib import closing
def paired():
    out=Z/'summaries'
    groups=['marginal','forest','other','mmd','hsic']
    names=sum([METHODS[g] for g in groups],[])
    cells=[c for c in readrows(out/'large_status.csv') if all(int(c[g])==30 for g in groups)]
    db=ROOT/'slow.sqlite'
    if not cells:return []
    table={int(c['cell']):np.full((30,len(names),4),np.nan) for c in cells}
    batches=set(i//L for i in table)
    def add(g,b,r,j,a):
        cell=b*L+j
        if cell not in table:return
        index=names.index(METHODS[g][0])
        dest=table[cell][r,index:index+len(METHODS[g])]
        assert np.isnan(dest).all()
        dest[:]=a[:,[0,1,5,10]]
    for g in groups[:3]:
        for fn in sorted((ROOT/g).glob('*.npz')):
            b,r,_=map(int,fn.stem.split('_'))
            if b not in batches:continue
            with np.load(fn,allow_pickle=False) as z:
                for j,vec in zip(z['indices'].astype(int),z['values']):add(g,b,r,int(j),vec)
    with closing(sqlite3.connect('file:'+str(db)+'?mode=ro',uri=True,timeout=40)) as con:
        for b,r,j,g,raw in con.execute("select b,r,j,mode,metrics from runs where mode in ('mmd','hsic')"):
            add(g,b,r,j,np.frombuffer(zlib.decompress(raw),'<f8').reshape(-1,len(FIELDS)))
    rows=[]
    for c in cells:
        a=table[int(c['cell'])]
        assert np.isfinite(a).all()
        assert np.max(np.ptp(a[:,:,3],axis=1))<1e-12
        delta=a[:,names.index('RF-OOB'),0,None]-a[:,:,0]
        diff=delta.mean(0);hw=t.ppf(.975,29)*delta.std(0,ddof=1)/np.sqrt(30)
        for mi,name in enumerate(names):
            rows.append(dict(**{s:c[s] for s in list(c)[:7]},method=name,reps=30,
                         f1=a[:,mi,0].mean(),auc=a[:,mi,1].mean(),adjusted=a[:,mi,2].mean(),
                         RF_OOB_minus_method=diff[mi],lo=diff[mi]-hw[mi],hi=diff[mi]+hw[mi],
                         RF_OOB_wins=(delta[:,mi]>0).sum(),ties=(delta[:,mi]==0).sum(),RF_OOB_losses=(delta[:,mi]<0).sum()))
    emitcsv(out/'paired_grid.csv',rows)
    return rows
if __name__=='__main__':print(len(paired()),'paired cell by method summaries')

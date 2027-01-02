"""Independent sensitivity check. Run once with a new seed namespace after the main study.
Does a centered third moment remove the simple product distractor just as well?
Run 500 paired replications on each of d00,d05,d08,collision,mixed,proxy with unchanged split.
Two-sided 5% confirmation for the single discovery winner. No path fitting or tuning.
"""
import numpy as np
import sys, csv, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from study20 import N,patterns,walsh,data,stats,target,name,dev,clone

def centered(n):
    # Influence function of the third central mixed moment with estimated means.
    p=n/N
    ctr=patterns[None,:,:]-(p@patterns)[:,None,:]
    x,y,z=(ctr[:,:,i] for i in range(3))
    avg=lambda a:(a*p).sum(axis=1)
    t=avg(x*y*z)
    influence=x*y*z-t[:,None]-x*avg(y*z)[:,None]-y*avg(z*x)[:,None]-z*avg(x*y)[:,None]
    return t,avg(influence**2)/N

def both(x):
    p,l=stats(x[:N]);q,r=stats(x[N:])
    b0,v0=centered(p);b1,v1=centered(q)
    cz=(b1-b0)/np.sqrt(v1+v0)
    raw=(r-l)/np.sqrt((2-r*r-l*l)/N)
    full=(p.min(1)>0)&(q.min(1)>0)
    p=np.maximum(p,.5);q=np.maximum(q,.5)
    lz=((np.log(q)-np.log(p))@walsh[-1])/np.sqrt((1/p+1/q).sum(axis=1))
    return [raw,cz,np.where(full,lz,0.)]

def run(rep):
    rows=[]
    for setting,x in data(rep,2):
        if setting not in ('d00','d05','d08','collision','mixed','proxy'):continue
        for method,dis,hold in zip(('raw','center','log'),both(x[dev]),both(x[~dev])):
            j=abs(dis).argmax()
            assert np.isfinite(dis).all() and np.isfinite(hold).all()
            rows.append([rep,setting,method,name(j),dis[j],hold[j],int(abs(hold[j])>=1.95996398454),int(j==target),int(j in (target,clone))])
    return rows

if __name__=='__main__':
    import hashlib
    for line in Path('CENTER_LOCK.sha256').read_text().splitlines():
        h,path=line.split('  ');assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
    with open(sys.argv[1],'x',newline='') as f, ProcessPoolExecutor(4) as workers:
        t=time.perf_counter()
        out=csv.writer(f)
        out.writerow('rep setting method winner discovery_z held_z reject exact group'.split())
        for rows in workers.map(run,range(500),chunksize=5):out.writerows(rows)
        print('elapsed',time.perf_counter()-t)

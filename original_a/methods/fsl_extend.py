"""FSL-Net on additional small-p paired panels. Use the same X, support and seed as wide/."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import csv, sys, time, hashlib, json
sys.dont_write_bytecode=True
BASE=Path(__file__).resolve().parent
WIDE=BASE.parent/'wide' if (BASE.parent/'wide').exists() else BASE.parent
sys.path[0:0]=[str(WIDE),str(BASE.parent)]
from engine import data,task_list,pools
from broaden import more,generate_more
from controls import tasks as control_tasks
from fsl_port import predict
import numpy as np

def groups():
    ctr=[t for t in control_tasks() if t[0] in ('pools','extra') and pools(t[0])[t[1]].shape[1]<=60]
    extra=[t for t in task_list('extra') if pools(t[0])[t[1]].shape[1]<=60]
    week=[t for t in task_list('week') if data(t,0)[0].shape[1]<=60]
    sens=[t for t in more() if t[0]=='sensitivity']
    modal=[t for t in more() if t[0]=='modal']
    return [('controls',ctr,5),('extra',extra,5),('sensitivity',sens,10),('week',week,10),('modal',modal,20)]

def run(include_modal=True):
    start=time.perf_counter()
    cache=BASE/'extend'
    cache.mkdir(exist_ok=True)
    header=['suite','panel','kind','level','rep','seed','feature','score','truth','x_sha']
    done=[];count=0;hits=0
    parts=groups()
    print([(s,len(ts),n) for s,ts,n in parts],flush=True)
    for label,tasks,reps in parts:
        if label=='modal' and not include_modal:continue
        for rep in range(reps):
            path=cache/f'{label}_{rep:03d}.csv'
            scores={}
            if not path.exists():
                tmp=path.with_suffix('.tmp')
                with tmp.open('w',newline='') as f:
                    w=csv.writer(f)
                    for i,task in enumerate(tasks):
                        make=generate_more if task[0] in ('sensitivity','modal') else data
                        X,S,seed,*_=make(task,rep)
                        X=np.ascontiguousarray(X,dtype='f')
                        n=len(X)//2
                        assert len(X)==2*n and 1<X.shape[1]<=60
                        sha=hashlib.sha256(X.tobytes()).hexdigest()
                        key=(X.shape,sha)
                        if key not in scores:scores[key]=predict(X[:n],X[n:])
                        else:hits+=1
                        v=scores[key]
                        assert np.isfinite(v).all() and v.shape==(X.shape[1],)
                        for j,s in enumerate(v):w.writerow([*task,rep,seed,j,float(s),int(j in S),sha])
                        if (i+1)%40==0:print(label,rep,i+1,round(time.perf_counter()-start,3),flush=True)
                tmp.replace(path)
            count+=len(tasks)
            done.append(path)
            dest=BASE/'extend_scores.csv'
            tmp=dest.with_suffix('.tmp')
            with tmp.open('w',newline='') as f:
                w=csv.writer(f);w.writerow(header)
                for d in done:
                    with d.open() as g:f.write(g.read())
            tmp.replace(dest)
            print('DONE',label,rep,count,hits,round(time.perf_counter()-start,3),flush=True)
if __name__=='__main__':
    if '--cpu' in sys.argv:
        import fsl_cpu
        fsl_cpu.enable()
    run('--omit-modal' not in sys.argv)

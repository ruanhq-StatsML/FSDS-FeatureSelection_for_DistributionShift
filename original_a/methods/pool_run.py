"""Run pretrained FSL-Net CPU (NumPy) on all paired cases from engine.py."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import csv, sys, time, hashlib
BASE=Path(__file__).resolve().parent
sys.path[0:0]=[str(BASE.parent/'wide'),str(BASE.parent)]
from engine import data,task_list
from fsl_port import predict
import numpy as np
def run(reps=5):
    start=time.perf_counter(); tasks=task_list('pools')
    print(len(tasks),flush=True)
    cache=BASE/'pool'
    cache.mkdir(exist_ok=True)
    def out(rep):return cache/f'pool_{rep:03d}.csv'
    header=['suite','panel','kind','level','rep','seed','feature','score','truth','x_sha']
    for rep in range(reps):
        path=out(rep)
        if not path.exists():
            tmp=path.with_suffix('.tmp')
            with tmp.open('w',newline='') as f:
                w=csv.writer(f)
                for i,task in enumerate(tasks):
                    X,S,seed,actual=data(task,rep)
                    X=np.ascontiguousarray(X,dtype='f')
                    n=len(X)//2
                    v=predict(X[:n],X[n:])
                    assert np.isfinite(v).all() and v.shape==(X.shape[1],)
                    sha=hashlib.sha256(X.tobytes()).hexdigest()
                    for j,s in enumerate(v):
                        w.writerow([*task,rep,seed,j,float(s),int(j in S),sha])
                    if i%30==0:print(rep,i,round(time.perf_counter()-start,3),flush=True)
            tmp.replace(path)
        dest=BASE/'pool_scores.csv'
        tmp=dest.with_suffix('.tmp')
        with tmp.open('w',newline='') as f:
            w=csv.writer(f);w.writerow(header)
            for r in range(rep+1):
                with out(r).open() as g:w.writerows(csv.reader(g))
        tmp.replace(dest)
        print('DONE',rep,round(time.perf_counter()-start,3),flush=True)
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 5)

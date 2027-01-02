from scoring import *
from bridge import cases,bridge,dense
from design import pick,rag
import time,json,csv,argparse,multiprocessing as mp,hashlib
from functools import lru_cache
@lru_cache(None)
def pools(file):
    return dict(np.load(BASE/'sources'/(file+'.npz'),allow_pickle=False))
def task_list(part):
    tasks=[]
    if part in ('pools','extra'):
        for key,X in pools(part).items():
            p=X.shape[1]
            for level in ['sparse','dense']:
                if level=='dense' and p==2:continue
                for kind in ['mean','scale','shuffle','nonlinear']:
                    tasks.append((part,key,kind,level))
    if part=='uhd':
        for k in [10,1000,4000]:
            for kind in ['mean','scale','energy','corr']:
                if kind=='energy' and k==10:continue
                tasks.append((part,'Gaussian',kind,str(k)))
        for key,ks,changes in [('Pick',[10,230,922],['mean','scale','shuffle']),('RAG',[10,1000,4000],['drop','shuffle'])]:
            for k in ks:
                for kind in changes:tasks.append((part,key,kind,str(k)))
    if part=='bridge':
        for case in cases:
            tasks.append((part,case,case.split('_')[0],case.split('_')[1]))
    if part=='week':
        from historical import hist_tasks
        tasks+=hist_tasks()
    return tasks
def data(task,rep):
    part,key,kind,level=task
    seed=2451+7919*rep
    rng=np.random.default_rng(seed)
    r=np.random.default_rng(seed+133)
    if part=='bridge':return bridge(key,rep)
    if part=='week':
        from historical import hist_draw
        return hist_draw(task,rep)
    if part=='uhd':
        k=int(level);n=100
        if key=='Gaussian':return dense(kind,k,10000,n,rep)
        if key=='Pick':
            z=pick();X=z[rng.permutation(len(z))[:2*n]].copy()
        if key=='RAG':
            z=rag()[0];X=z[rng.permutation(z.shape[0])[:2*n]].toarray()
        p=X.shape[1]
    else:
        z=pools(part)[key];p=z.shape[1]
        n=min(100,len(z)//2);X=z[rng.permutation(len(z))[:2*n]].copy()
        k=max(1,round(.05*p)) if level=='sparse' else min(p-1,max(2,round(.5*p)))
    S=r.permutation(p)[:k]
    Y=X[n:];raw=Y[:,S].copy()
    sign=np.random.default_rng(seed+177).choice([-1,1],p)[S]
    if kind=='mean':Y[:,S]+=.6*sign
    if kind=='scale':Y[:,S]*=1.75
    if kind=='drop':
        # Coupled Bernoulli masks on a term-by-document layout.
        Y[:,S]*=rng.random((k,n)).T>=.9
    if kind=='shuffle':
        for j in S:Y[:,j]=Y[rng.permutation(n),j]
    if kind=='nonlinear':
        z=raw.astype('d');Y[:,S]+=.5*(.75*np.sin(z)+.35*z*z+.25*z*np.roll(z,-1,axis=1))
    return X,S,seed,int(np.sum((Y[:,S]!=raw).any(0)))
def draw(item):
    task,rep=item;part,key,kind,level=task
    filename='_'.join(task)+f'_{rep:03}.json'
    path=BASE/'grid'/filename
    if path.exists():return
    t0=time.time();X,S,seed,*actual=data(task,rep)
    X=np.ascontiguousarray(X,dtype='f');n=len(X)//2;p=X.shape[1]
    trees=(150,)
    if part=='uhd' and key=='Gaussian':trees=(50,150,300,600)
    if part=='uhd' and key!='Gaussian' and kind in ('shuffle','drop'):trees=(50,150,300)
    if part=='bridge':trees=(50,150,300,600)
    score=all_scores(X,S,seed,trees=trees,corr=(p<=1200 or kind=='corr'),hsic=(p<=60),et=True)
    obj=dict(suite=part,panel=key,kind=kind,level=level,n=n,p=p,k=len(S),rep=rep,seed=seed,edited_k=actual[0] if actual else None,
             support=S.tolist(),x_sha=hashlib.sha256(X.tobytes()).hexdigest(),results=score,sec=time.time()-t0)
    tmp=path.with_suffix('.'+str(os.getpid())+'.tmp');tmp.write_text(json.dumps(obj,allow_nan=False));tmp.replace(path)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('part')
    ap.add_argument('reps',type=int)
    ap.add_argument('jobs',type=int)
    ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--rev',action='store_true')
    a=ap.parse_args()
    tasks=task_list(a.part)
    items=[(k,r) for r in range(a.start,a.reps) for k in tasks]
    if a.rev:items=items[::-1]
    print(a.part,len(tasks),len(items),flush=True)
    t0=time.time()
    with mp.Pool(a.jobs) as pool:
        for j,_ in enumerate(pool.imap_unordered(draw,items,chunksize=1),1):
            if j%10==0 or j==len(items):print(j,round(time.time()-t0,1),flush=True)

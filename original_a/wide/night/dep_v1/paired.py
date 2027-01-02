"""Same-scoring dependency controls. Run from wide after source env.sh."""
import os,sys,time,json,hashlib,sqlite3,zlib,fcntl,multiprocessing as mp
from pathlib import Path
HERE=Path(__file__).resolve().parent
W=HERE.parents[1]
sys.path[:0]=[str(W),str(W/'night'/'trees')]
import treegrid as tg
from bridge import dense
from rfperm_dgp.generate_dependence_shift import generate
from scipy.stats import rankdata
from fastforest import mdi
import numpy as np
L=tg.L
# Replay, two padded dimensions and a sparse/dense Gaussian correlation control.
CELLS=[('MixedOrder',12,200,7),('MixedOrder',100,200,7),('Corr',500,100,10),('MixedOrder',500,200,7),('Corr',500,100,200)]
def draw(task):
    name,p,n,k,r=task;seed=2451+7919*r
    if name=='Corr':
        X,S,seed=dense('corr',k,p,n,r)
        perm=np.arange(p)
    else:
        x0,x1,t=generate(n=n,seed=seed)
        assert name=='MixedOrder' and k==7 and np.array_equal(np.where(t.conditional_distribution_shift)[0],np.arange(7))
        core=np.vstack([x0,x1]).astype(np.float32)
        noise=np.random.default_rng([seed,718013]).random((p-12,2*n),dtype=np.float32).T
        perm=np.random.default_rng([seed,718014]).permutation(p) if p!=12 else np.arange(p)
        X=np.ascontiguousarray(np.column_stack([core,noise])[:,perm])
        S=np.argsort(perm)[:k]
        assert np.array_equal(X[:,np.argsort(perm)[:12]],core)
    return X,S,perm,seed
def digest(X,S):
    return hashlib.sha256(X.tobytes()+S.astype('<i8').tobytes()).hexdigest()
def evaluate(task):
    name,p,n,k,r=task
    X,S,perm,seed=draw(task)
    tie=np.random.default_rng(seed+107).random(p)[perm]
    ranking,items=tg.selections(X,tie,perm,seed,k)
    record=dict(seed=seed,sha=digest(X,S),support=S.tolist(),rows={})
    def score(label,v,ids=None,covered=None,domain_auc=None):
        if ids is None:ids=np.arange(p)
        assert np.isfinite(v).all() and len(ids)>=k
        ix=np.lexsort((tie[ids],-v))
        sel=ids[ix[:k]]
        hits=np.isin(S,sel)
        retained=np.isin(S,ids)
        d=dict(hits=int(hits.sum()),kept=int(retained.sum()),top=sel.tolist(),selected=np.flatnonzero(hits).tolist())
        if covered is not None:
            d['split']=int(np.isin(S,ids[covered]).sum())
            d['domain_auc']=domain_auc
        assert label not in record['rows']
        record['rows'][label]=d
    scores=L.marg(X)
    scores.update(L.extra(X,seed,True,False,True))
    scores.update(L.hs(X))
    scores['MMD-LOCO']=L.fast_mmd(X[:n],X[n:]).round(14)
    assert len(scores)==12 and np.array_equal(ranking,np.lexsort((tie,-scores['W1'])))
    for label,vec in scores.items():score(label,vec)
    y=np.repeat([0.,1.],n)
    rng=np.random.default_rng(seed+903)
    masks=np.column_stack([rng.permutation(2*n) for _ in range(10)]).astype('i')
    for tag,idx,_ in items:
        Y=X if idx is None else np.ascontiguousarray(X[:,idx])
        for nt,rf in tg.prefixes(Y,seed,tg.BUDGET):
            v,pred=L.calc(Y,y,rf,masks)
            used=np.concatenate([t.tree_.feature for t in rf.estimators_])
            covered=np.bincount(used[used>=0],minlength=Y.shape[1])>0
            auc=(rankdata(pred)[n:].sum()-n*(n+1)/2)/n**2
            score(f'{tag}_{nt}',v,idx,covered,float(auc))
            if nt==150 and tag=='full':
                score('RF-MDI',mdi(rf.estimators_),idx,covered,float(auc))
    assert len(record['rows'])==13+4*len(items)
    return task,zlib.compress(json.dumps(record,allow_nan=False,separators=(',',':')).encode(),3)
def connect():
    db=sqlite3.connect(HERE/'dependency.sqlite',timeout=50)
    db.execute('create table if not exists runs(name text,p int,n int,k int,r int,data blob,primary key(name,p,n,k,r)) without rowid')
    return db
def run(jobs):
    lock=(HERE/'run.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return
    with mp.get_context('fork').Pool(jobs) as pool:
        db=connect()
        seen=set(db.execute('select name,p,n,k,r from runs'))
        for cell in CELLS:
            tasks=[(*cell,r) for r in range(30) if (*cell,r) not in seen]
            print(time.strftime('%FT%TZ',time.gmtime()),cell,len(tasks),'remaining',flush=True)
            for i,(task,raw) in enumerate(pool.imap_unordered(evaluate,tasks,chunksize=1)):
                db.execute('insert into runs values (?,?,?,?,?,?)',(*task,raw));db.commit()
                if i%5==4:print(time.strftime('%FT%TZ',time.gmtime()),task[:4],i+1,'new',flush=True)
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 2)

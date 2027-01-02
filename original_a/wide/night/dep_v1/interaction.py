"""Diagnostic rank moments. Does not read support, group membership or k to score."""
from paired import *
import subprocess,ctypes as ct
from math import log,sqrt
lib=HERE/'moment.so'
if not lib.exists() or lib.stat().st_mtime < (HERE/'moment.cpp').stat().st_mtime:
    dest=HERE/('temp'+str(os.getpid())+'.so')
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-fPIC','-shared',str(HERE/'moment.cpp'),'-o',str(dest)],check=True)
    os.replace(dest,lib)
scan=ct.CDLL(str(lib)).scan
scan.argtypes=[ct.c_int]*3+[ct.c_void_p]*4
scan.restype=None
def moments(X,check=False):
    N,p=X.shape
    assert N%4==0
    u=(rankdata(X,axis=0)-.5)/N
    b=np.concatenate([(u>=.5).T,(abs(u-.5)>=.25).T])
    y=np.arange(N)>=N//2
    m=(N+63)//64
    def bits(a):return np.ascontiguousarray(np.packbits(np.pad(a,((0,0),(0,64*m-N))),axis=1)).view(np.uint64)
    x=bits(b);lab=bits(y[None,:]);v=np.zeros(p,dtype='i');w=np.zeros_like(v)
    scan(N,p,m,x.ctypes.data,lab.ctypes.data,v.ctypes.data,w.ctypes.data)
    if check:
        from itertools import combinations,product
        s=b.astype(int)*2-1;t=y.astype(int)*2-1
        for degree,fast in [(2,v),(3,w)]:
            slow=np.zeros(p,dtype=int)
            for ids in combinations(range(p),degree):
                inds=np.array(ids)
                for mask in (product(range(2),repeat=2) if degree==2 else [(0,0,0)]):
                    f=s[inds+p*np.array(mask)].prod(0)
                    slow[inds]=np.maximum(slow[inds],abs(f@t))
            assert np.array_equal(slow,fast)
    pair=v/sqrt(N)-sqrt(2*log(2*4*(p-1)))
    triple=w/sqrt(N)-sqrt(2*log((p-1)*(p-2)))
    return {'Pair':pair,'Triple':triple,'PairTriple':np.maximum(pair,triple)}
def supplemental(task):
    name,p,n,k,r=task;X,S,perm,seed=draw(task)
    tie=np.random.default_rng(seed+107).random(p)[perm]
    rec=dict(seed=seed,sha=digest(X,S),rows={})
    start=time.process_time()
    v=moments(X,check=p==12 and r==0)
    rec['search_cpu']=time.process_time()-start
    # Same X, null domain labels, no use of truth in computing any score.
    null=moments(X[np.random.default_rng([seed,718015]).permutation(2*n)])
    v['PermutedLabels']=null['PairTriple']
    for label,z in v.items():
        top=np.lexsort((tie,-z))[:k]
        keep=np.isin(S,top)
        rec['rows'][label]=dict(hits=int(keep.sum()),kept=k,selected=np.flatnonzero(keep).tolist(),top=top.tolist())
    ranking=np.lexsort((tie,-v['PairTriple']))
    for pct in (20,50):
        d=(p*pct+99)//100
        if d<k:continue
        idx=np.sort(ranking[:d])
        inside=np.isin(idx,S)
        rec['retained'+str(pct)]=int(inside.sum())
        Y=np.ascontiguousarray(X[:,idx])
        y=np.repeat([0.,1.],n)
        gen=np.random.default_rng(seed+903)
        masks=np.column_stack([gen.permutation(2*n) for _ in range(10)]).astype('i')
        for nt,rf in tg.prefixes(Y,seed,tg.BUDGET):
            vimp,pred=L.calc(Y,y,rf,masks)
            top=idx[np.lexsort((tie[idx],-vimp))[:k]]
            used=np.concatenate([t.tree_.feature for t in rf.estimators_])
            covered=np.bincount(used[used>=0],minlength=d)>0
            hit=np.isin(S,top)
            rec['rows'][f'PairTriple_{pct}_{nt}']=dict(hits=int(hit.sum()),kept=int(inside.sum()),top=top.tolist(),
               selected=np.flatnonzero(hit).tolist(),split=int((inside&covered).sum()),
               domain_auc=float((rankdata(pred)[n:].sum()-n*(n+1)/2)/n**2))
    return task,zlib.compress(json.dumps(rec,allow_nan=False,separators=(',',':')).encode(),3)
def additional(njobs):
    lk=(HERE/'diag.lock').open('a')
    try:fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return
    for N in (200,400):
        moments(np.random.default_rng(987).normal(size=(N,12)),check=True)
    with mp.get_context('fork').Pool(njobs) as pool:
        db=connect()
        db.execute('create table if not exists diagnostic(name text,p int,n int,k int,r int,data blob,primary key(name,p,n,k,r)) without rowid')
        already=set(db.execute('select name,p,n,k,r from diagnostic'))
        for c in CELLS:
            tasks=[(*c,r) for r in range(30) if (*c,r) not in already]
            for j,(t,raw) in enumerate(pool.imap_unordered(supplemental,tasks,chunksize=1)):
                db.execute('insert into diagnostic values (?,?,?,?,?,?)',(*t,raw));db.commit()
                if j%5==4: print(time.strftime('%FT%TZ',time.gmtime()),t[:4],j+1,'diag',flush=True)
if __name__=='__main__':additional(int(sys.argv[1]) if len(sys.argv)>1 else 1)

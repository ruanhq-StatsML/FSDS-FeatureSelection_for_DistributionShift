"""Paired extension. Run from wide/ with source env.sh. One writer per job key."""
import sys,os,sqlite3,zlib,fcntl,time,hashlib,json,traceback,shutil,csv
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parents[1]))
import large as L
import numpy as np
from functools import lru_cache
SN=10.**np.linspace(-5,1,7)
CASES=('triple','H3','gated','sin3','cos3','interaction','mixed','quadratic','sin1','cos1','sin2','cos2')
GROUPS=('marginal','forest','other','mmd','hsic')
REST=('shadow','fsl','boruta','datafix','holdout','fixed','index','loco')
K=(5,10,15,20,25,30,'40pct')
LEVELS=(4,5,3,6,2,1,0)
def grid():
    for b,(p,n) in enumerate(L.BATCHES):
        for k0 in K:
            k=p*2//5 if k0=='40pct' else k0
            for name in CASES:
                for h in range(7):yield b,k,name,h
def plan():
    # Interleave intensities on one fixed sparse + dense slice before breadth.
    used=set()
    for h in LEVELS:
        for name in ('triple','H3','gated','sin3','cos3'):
            for k in (10,200):
                cell=(0,k,name,h);used.add(cell);yield cell
    for b in [0,1,8,2,16,3,24,4,32]+[j for j in range(40) if j not in (0,1,8,2,16,3,24,4,32)]:
        for h in LEVELS:
            for name in CASES:
                for i in (1,6,0,5,2,3,4):
                    k=K[i] if i!=6 else L.BATCHES[b][0]*2//5
                    cell=(b,k,name,h)
                    if cell not in used:yield cell
def original():
    for b in range(40):
        for i in (1,0,2,3,4,5):
            for h in LEVELS:
                for m in ('linear','nonlinear','highly_complex'):yield b,L.K.tolist()[i],m,h
@lru_cache(maxsize=2)
def base(b,r):
    p,n=L.BATCHES[b];seed=2451+7919*r
    a,s,t=np.random.SeedSequence([seed,p,n,630]).spawn(3)
    X=np.random.default_rng(a).standard_normal((2*n,p),dtype='f')
    ids=np.random.default_rng(s).permutation(p)[:p*2//5]
    sign=np.random.default_rng(t).choice([-1.,1.],len(ids))
    return X,ids,sign,seed
def gfun(z,name,seed):
    a,b,c=z,np.roll(z,-1,1),np.roll(z,-2,1)
    if name=='triple':return a*b*c
    if name=='H3':return sum(x**3-3*x for x in (a,b,c))/np.sqrt(18)
    if name=='quadratic':return (a*a+b*b+c*c-3)/np.sqrt(6)
    if name=='interaction':return (a*b+b*c+c*a)/np.sqrt(3)
    if name[:3] in ('cos','sin'):
        w=int(name[-1]);m=np.exp(-w*w/2)
        v=(np.cos(w*a)-m)*np.sqrt(2)/(1-m*m) if name.startswith('cos') else np.sin(w*a)/np.sqrt((1-m**4)/2)
        return (v+np.roll(v,-1,1)+np.roll(v,-2,1))/np.sqrt(3)
    if name=='gated':g=np.sin(a)*np.tanh(b)*np.sign(c)
    elif name=='mixed':
        rng=np.random.default_rng([seed,912]);g=np.zeros_like(a)
        t=(a-a.mean(0))/(a.std(0)+1e-8);z3=(t,np.roll(t,-1,1),np.roll(t,-2,1))
        for j,x in enumerate(z3):
            other=rng.choice([v for v in range(3) if v!=j])
            g+=rng.uniform(.5,1)*np.sin(x)+rng.uniform(.25,.5)*x*x+rng.uniform(.2,.35)*x*z3[other]
    else:raise ValueError(name)
    return (g-g.mean(0))/g.std(0)
def materialize(cell,r):
    b,k,name,h=cell
    if name in L.TYPES:return L.materialize(b,r,L.PARAMS.index((h,name,k)))
    A,ids,signs,seed=base(b,r);X=A.copy();S=ids[:k];n=len(X)//2
    z=X[n:,S].astype(float)
    X[n:,S]=z+np.sqrt(SN[h])*signs[:k]*gfun(z,name,seed)
    return X,S,seed,float(np.mean((X[n:,S]-z)**2))
def fastscreen(X):
    n=len(X)//2
    return (np.abs(np.sort(X[:n],axis=0)-np.sort(X[n:],axis=0)).mean(0,dtype='d')/np.maximum(X.std(0,dtype='d'),1e-9)).round(10)
def evalfs(X,S,tie,seed,ids):
    # Full p scoring. Dropped features are always ranked last; at d<k count only d picks.
    t=time.process_time()
    Y=X if ids is None else np.ascontiguousarray(X[:,ids])
    p=X.shape[1];k=len(S);d=Y.shape[1]
    if ids is None:ids=np.arange(p)
    q=np.isin(ids,S);f=np.flatnonzero(q)
    _,info,scores=L.forest(Y,f if len(f)>0 else np.array([0]),seed,(150,))[0]
    rfsec=time.process_time()-t;t=time.process_time()
    scores.update(L.hs(Y));hssec=time.process_time()-t
    keep=len(f)/k
    res={}
    for m,v in scores.items():
        assert np.isfinite(v).all()
        idx=np.lexsort((tie[ids],-v))
        hits=int(q[idx[:min(k,d)]].sum());rr=hits/k
        assert rr<=keep+1e-10
        cut=v[idx[min(k,d)-1]];hitfrac=(q[v>cut].sum()+q[v==cut].mean()*(min(k,d)-(v>cut).sum()))/k
        # Full-space rank area with a tied bottom for all discarded features.
        vv=np.full(p,v.min()-1.-abs(v.min()));vv[ids]=v
        metrics=L.measure(vv,S,tie)
        if d>=k:assert metrics['hits']==hits
        metrics.update(f1=rr,frac=hitfrac,hits=hits,adjusted=(rr-k/p)/(1-k/p),kept=keep,d=d,
                       fit_cpu=rfsec if m.startswith('RF-') else hssec)
        if m.startswith('RF-'):
            metrics.update(domain_auc=info['domain_auc'],split=float(np.sum(scores['RF-MDI'][f]>0)/k),
              split_cond=float(np.mean(scores['RF-MDI'][f]>0)) if len(f) else None,all_split=float(info['all_split']))
        res[m]=metrics
    return res
def assess(cell,r,mode):
    X,S,seed,power=materialize(cell,r);p=X.shape[1];tie=np.random.default_rng(seed+107).random(p)
    rec=dict(seed=seed,empirical_power=power,hash=hashlib.sha256(X.tobytes()+np.asarray(S,dtype='<i8').tobytes()).hexdigest())
    if mode=='core':
        rec['full']=evalfs(X,S,tie,seed,None)
        for lane in ('marginal','other','mmd'):
            out=L.small_metrics(L.marg(X),S,tie) if lane=='marginal' else L.one(lane,X,S,seed,tie)
            rec['full'].update(out)
        assert len(rec['full'])==14
    if mode in ('screen','core','old'):
        t=time.process_time()
        w=fastscreen(X);order=np.lexsort((tie,-w));rec['screen_cpu']=time.process_time()-t
        if mode=='old':
            rec['full']=evalfs(X,S,tie,seed,None) # timing-matched validation replay, not new baseline seeds
            rec['full']['W1']=L.measure(w,S,tie)
        for pct in (20,50):
            if pct*p//100<len(S):continue # preregister d=20% only in sparse regimes
            ids=np.sort(order[:(pct*p+99)//100])
            rec['W1_'+str(pct)]=evalfs(X,S,tie,seed,ids)
    if mode in REST:
        rec[mode]=L.one(mode,X,S,seed,tie)
    return rec
def connect():
    db=sqlite3.connect(H/'hard.sqlite',timeout=90)
    db.execute('CREATE TABLE IF NOT EXISTS runs (mode TEXT,b INT,k INT,name TEXT,h INT,r INT,packed BLOB, PRIMARY KEY(mode,b,k,name,h,r)) WITHOUT ROWID')
    return db
def pack(rec):
    return zlib.compress(json.dumps(rec,allow_nan=False,default=lambda o:o.item(),separators=(',',':')).encode(),3)
def unpack(b):return json.loads(zlib.decompress(b))
def tasks(which):
    if which=='old':
        for cell in original():yield cell,'old'
    elif which=='slow':
        for cell in plan():
            for lane in REST:yield cell,lane
    else:
        for cell in plan():yield cell,'core'
def worker(which,number,workers):
    db=connect()
    for cell,mode in tasks(which):
        done={r for r, in db.execute('SELECT r FROM runs WHERE mode=? AND b=? AND k=? AND name=? AND h=?',(mode,*cell))}
        if len(done)==30:continue
        for r in range(number,30,workers):
            if r in done:continue
            while shutil.disk_usage(H).free < 65*2**20:time.sleep(60)
            for i in range(3):
                try:
                    raw=pack(assess(cell,r,mode))
                    db.execute('INSERT INTO runs VALUES (?,?,?,?,?,?,?)',(mode,*cell,r,raw));db.commit()
                    break
                except Exception:
                    db.rollback()
                    with open(H/'errors.log','a') as f:print(cell,r,mode,i,traceback.format_exc(),file=f,flush=True)
                    if i==2:raise
                    time.sleep(2)
        if number==0:print(time.strftime('%FT%T', time.gmtime()),mode,cell,flush=True)
def start(which,workers):
    import multiprocessing as mp
    ff=(H/(which+'.lock')).open('a')
    try:fcntl.flock(ff,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:print(which,'active');return
    ps=[mp.get_context('fork').Process(target=worker,args=(which,j,workers)) for j in range(workers)]
    for p in ps:p.start()
    for p in ps:p.join()
    if any(p.exitcode for p in ps):raise SystemExit(1)
if __name__=='__main__':
    if sys.argv[1]=='check':
        assert len(set(grid()))==len(set(plan()))==len(list(plan()))==23520
        assert len(set(original()))==5040
        for b in [0,39]:
            x,i,s,z=L.base(b,7);y,j,t,w=base(b,7)
            assert np.array_equal(x,y) and np.array_equal(i,j[:30]) and np.array_equal(s,t[:30]) and z==w
        for mode,cell in [('core',(0,10,'triple',4)),('old',(0,10,'linear',4))]:
            o=unpack(pack(assess(cell,0,mode)))
            print(mode,{k:v['RF-OOB']['f1'] for k,v in o.items() if isinstance(v,dict)})
        print('checked')
    else:start(sys.argv[1],int(sys.argv[2]))

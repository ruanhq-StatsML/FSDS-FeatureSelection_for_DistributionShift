"""Independent ratio ablation with common nested Gaussian draws and fixed budgets."""
from hard_run import *
import multiprocessing as mp
NS=(100,200,400,800)
RS=(.5,1,1.25,2,2.5,4,5,8,10,12.5)
TAIL=(20,25,50,100)
PANEL=tuple((int(n*t),n) for n in NS for t in RS+TAIL if int(n*t)<=10000)
NAMES=L.TYPES+CASES
SCHEMES=('k10','dense','dense_energy')
def plan_r():
    watched=set()
    # Matched 2 by 2 and a fixed-n sweep. Then broaden in SNR, mechanism and density.
    first=[(100,100),(200,100),(100,200),(200,200),(50,100),(400,100),(500,100),(1000,100),(400,200),(400,400),(400,800)]
    rest=[pn for pn in PANEL if pn not in first]
    for m,h,a in [('nonlinear',4,'k10'),('triple',4,'k10'),('linear',4,'k10'),('highly_complex',4,'k10'),('nonlinear',4,'dense'),('nonlinear',4,'dense_energy')]:
        for p,n in first[:8]:
            key=p,n,m,h,a;watched.add(key);yield key
    for h in LEVELS:
        for name in NAMES:
            for j in SCHEMES:
                for p,n in first+rest:
                    key=p,n,name,h,j
                    if key not in watched:yield key
def params(c):
    p,n,m,h,a=c;k=10 if a=='k10' else 2*p//5
    r=SN[h]*(10/k if a=='dense_energy' else 1.)
    return k,r
def generate(c,r):
    p,n,m,h,a=c;k,snr=params(c)
    seed=2451+7919*r
    # Each original column has the same stream across all widths and sample sizes.
    rng=np.random.default_rng([seed,554927])
    A=rng.standard_normal((p,2,800),dtype=np.float32)[:,:,:n]
    perm=np.random.default_rng([seed,554928]).permutation(p)
    X=np.ascontiguousarray(A.transpose(1,2,0).reshape(2*n,p)[:,perm])
    S=np.argsort(perm)[:k]
    signs=np.random.default_rng([seed,554929]).choice([-1.,1.],k)
    z=X[n:,S].astype('d')
    g=L.plant(z,m) if m in L.TYPES else gfun(z,m,seed)
    X[n:,S]=z+np.sqrt(snr)*signs*g
    return X,S,seed,float(((X[n:,S]-z)**2).mean()),perm
def runone(c,r):
    begin=time.time();t0=time.process_time()
    X,S,seed,power,perm=generate(c,r);p,n,m,h,a=c
    ties=np.random.default_rng(seed+107).random(p)[perm]
    order=np.argsort(np.random.default_rng([seed,554930]).random(p)[perm])
    raw=dict(seed=seed,energy=power,hash=hashlib.sha256(X.tobytes()+S.astype('<i8').tobytes()).hexdigest(),begin=begin)
    t=time.process_time()
    sc=fastscreen(X);ranking=np.lexsort((ties,-sc))
    raw['screen_cpu']=time.process_time()-t
    raw['full']=evalfs(X,S,ties,seed,None)
    for lane in ('marginal','other','mmd'):
        out=L.small_metrics(L.marg(X),S,ties) if lane=='marginal' else L.one(lane,X,S,seed,ties)
        raw['full'].update(out)
    assert len(raw['full'])==14
    for pct in ((20,50) if a=='k10' else (50,)):
        d=(pct*p+99)//100
        for name,ix in [('W1',ranking),('random',order)]:
            ids=np.sort(ix[:d]);res=evalfs(X,S,ties,seed,ids)
            raw[name+'_'+str(pct)]=res
            if name=='W1' and d==len(S):assert abs(res['RF-OOB']['f1']-raw['full']['W1']['f1'])<1e-10
    raw.update(cpu=time.process_time()-t0,wall=time.time()-begin)
    return raw
def con():
    db=sqlite3.connect(H/'ratio.sqlite',timeout=120)
    db.execute('CREATE TABLE IF NOT EXISTS data(p INT,n INT,mechanism TEXT,h INT,scheme TEXT,r INT,record BLOB,PRIMARY KEY(p,n,mechanism,h,scheme,r)) WITHOUT ROWID')
    return db
def loop(j,J):
    db=con()
    for c in plan_r():
        finished={r for r, in db.execute('SELECT r FROM data WHERE p=? AND n=? AND mechanism=? AND h=? AND scheme=?',c)}
        if len(finished)==30:continue
        for r in range(j,30,J):
            if r in finished:continue
            while shutil.disk_usage(H).free<65*2**20:time.sleep(60)
            for attempt in range(3):
                try:
                    raw=pack(runone(c,r))
                    db.execute('INSERT INTO data VALUES(?,?,?,?,?,?,?)',(*c,r,raw));db.commit()
                    break
                except Exception:
                    db.rollback()
                    with open(H/'errors.log','a') as f:print('ratio',c,r,attempt,traceback.format_exc(),file=f,flush=True)
                    if attempt==2:raise
                    time.sleep(3)
        if j==0:print(time.strftime('%FT%T',time.gmtime()),c,flush=True)
def main():
    f=(H/'ratio.lock').open('a')
    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:print('ratio active');return
    assert len(set(PANEL))==49 and len(set(plan_r()))==len(list(plan_r()))==15435
    assert all((p,n) in PANEL for p,n,*_ in plan_r())
    x,s,_,_,u=generate((100,100,'nonlinear',4,'k10'),0)
    y,t,_,_,v=generate((200,200,'nonlinear',4,'k10'),0)
    assert np.array_equal(x[:,np.argsort(u)],y[np.r_[0:100,200:300]][:,np.argsort(v)[:100]])
    print('nested and manifest tests passed',len(PANEL),len(set(plan_r())),flush=True)
    workers=int(sys.argv[1]) if len(sys.argv)>1 else 2
    ps=[mp.get_context('fork').Process(target=loop,args=(j,workers)) for j in range(workers)]
    for p in ps:p.start()
    for p in ps:p.join()
    if any(p.exitcode for p in ps):raise SystemExit(1)
if __name__=='__main__':main()

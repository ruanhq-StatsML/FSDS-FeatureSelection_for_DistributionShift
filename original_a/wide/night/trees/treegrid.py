"""Additional tree budgets on the frozen ratio panel. Each row is a complete paired seed."""
from pathlib import Path
import sys,os,time,hashlib,fcntl,sqlite3,zlib,traceback,shutil,json,multiprocessing as mp
T=Path(__file__).resolve().parent
H=T.parent/'hard'
sys.path.insert(0,str(H))
import ratio as D
from prefix import prefixes
import numpy as np
L=D.L
BUDGET=(50,150,300,600)
def sequence():
    head=[(2500,100,'nonlinear',4,'k10'),(10000,100,'linear',4,'k10'),(1000,100,'nonlinear',4,'k10'),
          (10000,100,'nonlinear',4,'k10'),(2500,100,'nonlinear',4,'dense'),
          (2500,100,'nonlinear',4,'dense_energy'),(5000,100,'triple',5,'k10'),(2500,100,'highly_complex',5,'k10')]
    seen=set()
    for key in head:
        yield key;seen.add(key)
    order=sorted(D.PANEL,key=lambda u:(u[0]/u[1]<10,u[1],-u[0]/u[1]))
    for h in D.LEVELS:
        for name in D.NAMES:
            for scheme in D.SCHEMES:
                for p,n in order:
                    c=p,n,name,h,scheme
                    if c not in seen:yield c
def selections(X,tie,perm,seed,k):
    p=X.shape[1]
    st=time.process_time()
    w=D.fastscreen(X)
    ranking=np.lexsort((tie,-w))
    sw=time.process_time()-st
    st=time.process_time()
    rnd=np.argsort(np.random.default_rng([seed,554930]).random(p)[perm])
    sr=time.process_time()-st
    items=[('full',None,0.)]
    for pct in (20,50):
        d=(pct*p+99)//100
        if d<k:continue
        for tag,o,t in [('W1',ranking,sw),('random',rnd,sr)]:
            now=time.process_time();ix=np.sort(o[:d])
            items.append((f'{tag}_{pct}',ix,t+(time.process_time()-now)))
    return ranking,items
def evaluate(X,S,seed,tie,idx,screen_sec):
    cpu=time.process_time
    t=cpu();p=X.shape[1];k=len(S);N=len(X)
    Y=X if idx is None else np.ascontiguousarray(X[:,idx])
    if idx is None:idx=np.arange(p)
    sub=cpu()-t
    d=len(idx);inside=np.isin(idx,S);sel=np.flatnonzero(inside);left=len(sel)
    assert d>=k
    y=np.repeat([0.,1.],N//2);rng=np.random.default_rng(seed+903)
    perm=np.column_stack([rng.permutation(N) for _ in range(10)]).astype('i')
    answer={}
    grow=0.;t=cpu()
    for nt,rf in prefixes(Y,seed,BUDGET):
        grow+=cpu()-t;t=cpu()
        sc,pred=L.calc(Y,y,rf,perm);vtime=cpu()-t
        assert np.isfinite(sc).all() and np.isfinite(pred).all()
        used=np.concatenate([tree.tree_.feature for tree in rf.estimators_])
        counts=np.bincount(used[used>=0],minlength=d)
        hit=(counts>0)
        order=np.lexsort((tie[idx],-sc));top=order[:k]
        hits=int(inside[top].sum())
        top_used=int((hit[top]&inside[top]).sum())
        rank_tie=sc==sc[order[k-1]]
        is_above=sc>sc[order[k-1]]
        fractional=(inside[is_above].sum()+inside[rank_tie].mean()*(k-is_above.sum()))/k
        mask=hit[sel];cross=int(mask.sum())
        assert 0<=top_used<=cross<=left<=k and top_used<=hits<=left
        assert np.all(sc[~hit]==0)
        ans=dict(d=d,kept=left,split_hits=cross,all_covered=int(hit.sum()),n_splits=int(counts.sum()),true_splits=int(counts[sel].sum()),
                 hits=hits,hits_split=top_used,hits_no_split=hits-top_used,zero_top=int((sc[top]==0).sum()),
                 f1=hits/k,frac=float(fractional),split=cross/k,split_cond=cross/left if left else None,
                 cpu_sec=screen_sec+sub+grow+vtime,grow_sec=grow,score_sec=vtime,screen_sec=screen_sec)
        answer[str(nt)]=ans
        t=cpu()
    return answer
def one(c,r):
    wall=time.time();cpu=time.process_time()
    X,S,seed,power,perm=D.generate(c,r);p=X.shape[1];k=len(S)
    tie=np.random.default_rng(seed+107).random(p)[perm]
    ranking,items=selections(X,tie,perm,seed,k)
    o=dict(seed=seed,k=k,energy=power,sha=hashlib.sha256(X.tobytes()+S.astype('<i8').tobytes()).hexdigest(),
           W1_hits=int(np.isin(ranking[:k],S).sum()),begin=wall,arms={})
    for tag,ix,sec in items:
        o['arms'][tag]=evaluate(X,S,seed,tie,ix,sec)
        if tag.startswith('W1') and len(ix)==k:assert all(v['hits']==o['W1_hits'] for v in o['arms'][tag].values())
    o.update(cpu=time.process_time()-cpu,wall=time.time()-wall)
    return o
def connect():
    db=sqlite3.connect(T/'trees.sqlite',timeout=120)
    db.execute('CREATE TABLE IF NOT EXISTS runs(p INT,n INT,mechanism TEXT,h INT,scheme TEXT,r INT,record BLOB,PRIMARY KEY(p,n,mechanism,h,scheme,r)) WITHOUT ROWID')
    return db
def worker(q):
    db=connect()
    while True:
        task=q.get()
        if task is None:break
        c,r=task
        while shutil.disk_usage(T).free<65*2**20:time.sleep(60)
        for attempt in range(3):
            try:
                rec=one(c,r)
                db.execute('INSERT INTO runs VALUES (?,?,?,?,?,?,?)',(*c,r,D.pack(rec)))
                db.commit()
                break
            except Exception:
                db.rollback()
                with (T/'errors.log').open('a') as f:print(c,r,attempt,traceback.format_exc(),file=f,flush=True)
                if attempt==2:raise
                time.sleep(1)
def run(njobs):
    f=(T/'trees.lock').open('a')
    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:print('trees already active');return
    assert len(list(sequence()))==len(set(sequence()))==15435 and set(sequence())==set(D.plan_r())
    ctx=mp.get_context('fork');q=ctx.Queue(maxsize=njobs+1)
    procs=[ctx.Process(target=worker,args=(q,)) for _ in range(njobs)]
    for sub in procs:sub.start()
    db=connect()
    for c in sequence():
        done={r for r, in db.execute('select r from runs where p=? and n=? and mechanism=? and h=? and scheme=?',c)}
        if len(done)==30:continue
        print(time.strftime('%FT%TZ',time.gmtime()),'dispatching',c,'missing',30-len(done),flush=True)
        for r in range(30):
            if r not in done:
                if not any(s.is_alive() for s in procs):raise SystemExit('No active worker')
                q.put((c,r))
    for sub in procs:q.put(None)
    for sub in procs:sub.join()
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 3)

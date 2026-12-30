"""Restartable 30-draw breadth-first replay of the frozen cross.py census."""
import os, sys
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
from collections import Counter,deque
import argparse, hashlib, json, zlib, sqlite3, time, signal, traceback, fcntl, multiprocessing as mp, resource, shutil

BASE=Path(__file__).resolve().parent
ROOT=BASE/'night'/'census'
DB=ROOT/'runs.sqlite3'
MODES=('base','shadow','boruta','datafix','fsl','holdout','loco','fixed','index')
COUNTS=(14,3,1,1,1,4,1,6,6)
NCASE=257
REPS=range(1,30)
TOTAL=NCASE*len(REPS)
JOB_ENV={}
def pack(obj):
    return zlib.compress(json.dumps(obj,separators=(',',':'),allow_nan=False).encode(),5)
def unpack(obj):
    return json.loads(zlib.decompress(obj))
def atom(name,d):
    path=ROOT/name
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=1,ensure_ascii=False)+'\n')
    tmp.replace(path)
def log_error(**row):
    row['time']=time.time()
    with (ROOT/'errors.jsonl').open('a') as f:
        f.write(json.dumps(row,ensure_ascii=False)+'\n')
        f.flush();os.fsync(f.fileno())
def frozen():
    cases=[]; methods={}
    for path in sorted((BASE/'cross').glob('*_0_base.json')):
        b=json.loads(path.read_text())
        key=(b['source'],b['panel'],b['density'])
        assert b['rep']==0 and b['seed']==2451 and b['mode']=='base'
        for m,c in zip(MODES,COUNTS):
            r=json.loads(path.with_name(path.name[:-9]+m+'.json').read_text()) if m!='base' else b
            assert all(r[z]==b[z] for z in ('source','panel','density','seed','rep','sha','support','n','p','k','edited'))
            names=sorted(row['method'] for row in r['results'])
            assert r['mode']==m and len(names)==len(set(names))==c
            assert methods.setdefault(m,names)==names
        cases.append((*key,b['p'],b['n'],b['k']))
    assert len(cases)==len(set(c[:3] for c in cases))==NCASE
    return sorted(cases,key=lambda c:(c[3],c[0],c[1],c[2])),methods
def connect(ro=False):
    db=sqlite3.connect(DB.as_uri()+'?mode=ro' if ro else str(DB),timeout=60,uri=ro)
    db.row_factory=sqlite3.Row
    db.execute('PRAGMA cache_size=-2048')
    if not ro:
        db.execute('PRAGMA synchronous=FULL')
        db.execute('PRAGMA wal_autocheckpoint=128')
    return db
def initialize():
    db=connect()
    assert db.execute('PRAGMA journal_mode=WAL').fetchone()[0]=='wal'
    db.executescript("""
    CREATE TABLE IF NOT EXISTS trials (
      id INTEGER PRIMARY KEY, source TEXT, panel TEXT, density TEXT,
      n INTEGER,p INTEGER,k INTEGER,edited INTEGER,rep INTEGER,seed INTEGER,
      sha TEXT NOT NULL,support BLOB NOT NULL,UNIQUE(source,panel,density,rep));
    CREATE TABLE IF NOT EXISTS parts (
      id INTEGER,mode TEXT,nresults INTEGER,sec REAL,done REAL,payload BLOB NOT NULL,
      PRIMARY KEY (id,mode), FOREIGN KEY (id) REFERENCES trials(id)) WITHOUT ROWID;
    CREATE VIEW IF NOT EXISTS completed AS
      SELECT id, SUM(nresults) AS nresults FROM parts GROUP BY id HAVING COUNT(*)=9 AND SUM(nresults)=37;
    """)
    db.close()
def records(complete_only=True,with_zero=False):
    """Stream cross.py-compatible dictionaries. Never fit any models."""
    if with_zero:
        for path in sorted((BASE/'cross').glob('*_0_*.json')):yield json.loads(path.read_text())
    if not DB.exists():return
    db=connect(True)
    try:
        sql='SELECT t.*,m.mode,m.sec,m.payload FROM trials t JOIN parts m USING(id)'
        if complete_only:sql+=' JOIN completed c USING(id)'
        sql+=' ORDER BY t.id,m.mode'
        for row in db.execute(sql):
            o=dict(row);o.pop('id')
            o['support']=unpack(o['support']);o['results']=unpack(o.pop('payload'))
            yield o
    finally:db.close()
def stats(db):
    rows=list(db.execute('SELECT t.rep,t.p,t.source,COUNT(*) n,SUM(m.nresults) k FROM trials t JOIN parts m USING(id) GROUP BY t.id'))
    ok=[r for r in rows if r['n']==9 and r['k']==37]
    return dict(utc_epoch=time.time(),rep0=NCASE,new_complete=len(ok),new_target=TOTAL,complete_with_zero=NCASE+len(ok),
        total_with_zero=NCASE+TOTAL,partial=len(rows)-len(ok),untouched=TOTAL-len(rows),
        modes=sum(r['n'] for r in rows),method_rows=sum(r['k'] for r in rows),complete_by_rep=dict(sorted(Counter(r['rep'] for r in ok).items())),
        complete_by_source=dict(Counter(r['source'] for r in ok)),
        complete_by_width=dict(Counter('p<=60' if r['p']<=60 else ('p<=1000' if r['p']<=1000 else 'p>1000') for r in ok)))
def resources():
    with open('/proc/meminfo') as f:mb=next(int(s.split()[1]) for s in f if s.startswith('MemAvailable:'))//1024
    return mb,shutil.disk_usage(ROOT).free//2**20
def prepare():
    import cross, quickpass
    from holdout import holdout
    import shap, xgboost
    from econml.dml import CausalForestDML
    import fsl_cpu
    quickpass.switch(quickpass.DenseRF)
    JOB_ENV.update(cross=cross,holdout=holdout)
def evaluate(mode,X,S,seed,Y):
    c=JOB_ENV['cross'];np=c.np
    if mode=='base':return c.all_scores(X,S,seed,trees=(150,),corr=True,hsic=True,et=True)
    if mode in ('fixed','index'):
        scores=c.targets(X,S,seed,Y if mode=='fixed' else np.arange(len(X),dtype=float))
    elif mode in ('holdout','loco'):scores=JOB_ENV['holdout'](X,seed,mode)
    else:scores=c.aux(X,S,seed,mode)
    tie=np.random.default_rng(seed+107).random(X.shape[1])
    results=[]
    for name,v in scores.items():
        assert len(v)==X.shape[1] and np.isfinite(v).all(),name
        results.append(dict(method=name,trees=0,**c.measure(v,S,tie)))
    return results
def init_worker():
    signal.signal(signal.SIGINT,signal.SIG_IGN)
    signal.signal(signal.SIGTERM,signal.SIG_DFL)
def fit(job):
    tid,case,rep=job
    src,panel,density,p,n,k=case
    c=JOB_ENV['cross']; methods=JOB_ENV['methods']
    key=dict(id=tid,source=src,panel=panel,density=density,rep=rep)
    db=connect()
    try:
        completed={r[0] for r in db.execute('SELECT mode FROM parts WHERE id=?',(tid,))}
        X,S,seed,Y,edited=c.make((src,panel),density,rep)
        assert (len(X)//2,X.shape[1],len(S),seed)==(n,p,k,2451+rep*7919)
        sha=hashlib.sha256(X.tobytes()).hexdigest()
        meta=(*case[:3],n,p,k,edited,rep,seed,sha,pack(S.tolist()))
        prior=db.execute('SELECT * FROM trials WHERE id=?',(tid,)).fetchone()
        if prior is not None:
            assert tuple(prior)[1:-1]==meta[:-1] and unpack(prior[-1])==S.tolist()
        failed=[]
        for mode in MODES:
            if mode in completed:continue
            if (ROOT/'STOP').exists() or JOB_ENV['stop'].is_set():break
            t0=time.monotonic()
            try:
                rows=evaluate(mode,X,S,seed,Y)
                assert sorted(x['method'] for x in rows)==methods[mode]
                assert hashlib.sha256(X.tobytes()).hexdigest()==sha,'input changed'
                body=pack(rows);sec=time.monotonic()-t0
                with db:
                    if prior is None:
                        db.execute('INSERT INTO trials VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',(tid,*meta))
                    db.execute('INSERT INTO parts VALUES (?,?,?,?,?,?)',(tid,mode,len(rows),sec,time.time(),body))
                prior=True
            except Exception:
                failed.append(dict(**key,mode=mode,detail=traceback.format_exc()[-2400:]))
        return failed,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024
    except Exception:
        return [dict(**key,mode='make',detail=traceback.format_exc()[-2400:])],0
    finally:db.close()
def launch(args):
    ROOT.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/'runner.lock').open('a+')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('Census already active. Use --status.')
    if (ROOT/'STOP').exists():raise SystemExit('STOP marker present. Remove it to resume.')
    mem,disk=resources()
    if mem<1000 or disk<100:raise SystemExit(f'Insufficient headroom: {mem} MiB available RAM, {disk} MiB disk.')
    print('Startup',os.getpid(),mem,'MiB RAM available',disk,'MiB disk available',flush=True)
    cases,methods=frozen()
    initialize()
    desc=dict(cases=[list(v) for v in cases],methods=methods,reps=list(REPS),zero='cross/*_0_*.json')
    if (ROOT/'design.json').exists():assert json.loads((ROOT/'design.json').read_text())==desc
    else:atom('design.json',desc)
    db=connect(True)
    finished={v[0] for v in db.execute('SELECT id FROM completed')}
    db.close()
    streams=[deque(),deque()]
    for rep in REPS:
        for j,case in enumerate(cases):
            tid=(rep-1)*NCASE+j+1
            if tid not in finished:streams[int(case[3]>60)].append((tid,case,rep))
    print('Pending, compact and wide',list(map(len,streams)),flush=True)
    if not any(streams):return
    ctx=mp.get_context('fork')
    stop=ctx.Event();JOB_ENV.update(stop=stop,methods=methods)
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,lambda *_: stop.set())
    prepare()
    pool=ctx.Pool(args.jobs,initializer=init_worker)
    db=connect(True)
    t0=time.monotonic();next_report=0.;running={};errors=0;retry=Counter();peak=0;terminated=False
    def report(label):
        now=stats(db);mem,disk=resources()
        atom('status.json',dict(now,state=label,pid=os.getpid(),elapsed_s=round(time.monotonic()-t0,2),workers=args.jobs,
            errors_this_launch=errors,mem_available_mib=mem,disk_available_mib=disk,peak_worker_mib=peak,
            active=[dict(id=u[0],source=u[1][0],panel=u[1][1],density=u[1][2],p=u[1][3],rep=u[2]) for u,_,_,_ in running.values()]))
        print(label,now['new_complete'],'/',TOTAL,'partial',now['partial'],'rows',now['method_rows'],'errors',errors,'elapsed',round(time.monotonic()-t0,1),'MiB',mem,disk,flush=True)
    try:
        while running or (any(streams) and not stop.is_set()):
            if (ROOT/'STOP').exists():stop.set()
            for slot,(u,job,lane,worker_pids) in list(running.items()):
                if not job.ready():
                    if not worker_pids.issubset({w.pid for w in pool._pool}):
                        log_error(id=u[0],mode='pool',detail='Worker exited unexpectedly, restart for unfinished modes.')
                        terminated=True;stop.set();break
                    continue
                del running[slot]
                try:failures,rss=job.get();peak=max(peak,rss)
                except Exception:failures=[dict(id=u[0],mode='worker',detail=traceback.format_exc()[-2400:])]
                if failures:
                    retry[u[0]]+=1
                    for failure in failures:
                        errors+=1
                        log_error(**failure,attempt=retry[u[0]],retry_queued=retry[u[0]]<=args.retries)
                    if retry[u[0]]<=args.retries:streams[lane].appendleft(u)
            if terminated:break
            if time.monotonic()>=next_report:
                report('stopping' if stop.is_set() else 'running')
                next_report=time.monotonic()+15
            if not stop.is_set():
                for slot in range(args.jobs):
                    if slot in running:continue
                    if not any(streams):break
                    preferred=1 if (slot==args.jobs-1 and args.jobs>1) else 0
                    if args.jobs==1:
                        preferred=0 if streams[0] and resources()[0]<2700 else min((k for k in (0,1) if streams[k]),key=lambda k:streams[k][0][0])
                    lane=preferred if streams[preferred] else 1-preferred
                    u=streams[lane][0];mem,disk=resources()
                    if disk<55:stop.set();log_error(mode='disk',detail='Disk low, paused');break
                    if mem<(900 if u[1][3]>1000 else 360):continue
                    if u[1][3]>1000 and any(v[0][1][3]>1000 for v in running.values()):continue
                    streams[lane].popleft()
                    running[slot]=(u,pool.apply_async(fit,(u,)),lane,{w.pid for w in pool._pool})
            time.sleep(.15 if running else 1.)
    finally:
        if terminated:pool.terminate()
        else:pool.close()
        pool.join()
        report('stopped' if stop.is_set() else ('complete' if stats(db)['new_complete']==TOTAL else 'incomplete'))
        db.close();lock.close()
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--jobs',type=int,default=2,choices=range(1,9))
    ap.add_argument('--retries',type=int,default=2)
    ap.add_argument('--status',action='store_true')
    ap.add_argument('--check',action='store_true')
    ap.add_argument('--verify-inputs',action='store_true')
    args=ap.parse_args()
    if args.status or args.check or args.verify_inputs:
        db=connect(True);print(json.dumps(stats(db),indent=2))
        if args.check or args.verify_inputs:
            assert db.execute('PRAGMA quick_check').fetchone()[0]=='ok'
            assert not list(db.execute('PRAGMA foreign_key_check'))
            methods=json.loads((ROOT/'design.json').read_text())['methods']
            for r in records(False):
                assert sorted(x['method'] for x in r['results'])==methods[r['mode']]
                assert r['seed']==2451+r['rep']*7919 and r['k']==len(set(r['support'])) and len(r['sha'])==64
            print('All committed records verified.')
        if args.verify_inputs:
            import cross
            nchecked=0
            for r in db.execute('SELECT * FROM trials ORDER BY id'):
                X,S,seed,Y,edited=cross.make((r['source'],r['panel']),r['density'],r['rep'])
                assert hashlib.sha256(X.tobytes()).hexdigest()==r['sha']
                assert (S.tolist(),seed,edited)==(unpack(r['support']),r['seed'],r['edited'])
                nchecked+=1
            print('All regenerated inputs, seeds and supports verified.',nchecked)
        db.close()
    else:launch(args)

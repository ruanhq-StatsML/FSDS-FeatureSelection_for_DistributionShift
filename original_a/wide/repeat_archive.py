"""Resume per-setting archive repetitions. The old tables are read-only."""
import os, sys
sys.dont_write_bytecode=True
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','LOKY_MAX_CPU_COUNT'):
    os.environ[k]='1'
import argparse, csv, io, fcntl, gzip, hashlib, json, random, signal, time, traceback
import multiprocessing as mp
from collections import Counter, defaultdict
from pathlib import Path
from datetime import datetime, timezone, timedelta

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'night'/'arch'
RESULTS=ROOT/'results'
METH=ROOT.parent/'methods' if (ROOT.parent/'methods').exists() else ROOT/'methods'
sys.path.insert(0,str(METH))
IDENT='suite panel kind level n p k'.split()
KEY=IDENT[:4]
SHADOW={'RF-Boruta','RF-Shadow','RF-PIMP'}
TREE={'RF-MDI-300','RF-OOB-300'}
COUNT=909
def stamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def table(path):
    with open(path,newline='') as f:
        yield from csv.DictReader(f)
def metadata(d):
    return tuple(d[k] for k in IDENT)
def methods(d):
    return d['method'],int(d['trees'])
def atomic(path,buf):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_bytes(buf)
    os.replace(tmp,path)
def as_csv(fields,rows):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fields,lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode('utf8')
def numseed(r):return 2451+7919*r

def plan():
    """Verify every completed baseline trial before offering additional seeds."""
    groups=defaultdict(dict)
    for d in table(RESULTS/'all_settings.csv'):
        t=metadata(d)
        assert methods(d) not in groups[t]
        groups[t][methods(d)]=int(d['reps'])
    assert len(groups)==COUNT
    trials=defaultdict(set)
    for d in table(RESULTS/'replicates.csv'):
        key=metadata(d)
        rep=int(d['rep'])
        assert key in groups and int(d['seed'])==numseed(rep)
        rec=trials[key,rep]
        assert methods(d) in groups[key] and methods(d) not in rec
        rec.add(methods(d))
    for file,names in [('shadow_check',SHADOW),('tree_control',TREE)]:
        seen=defaultdict(set)
        for d in table(RESULTS/(file+'.csv')):
            panel=tuple(d[k] for k in ['panel','kind','level'])
            r=int(d['rep'])
            assert 0<=r<5 and int(d['seed'])==numseed(r)
            s=seen[panel,r]
            assert d['method'] in names and d['method'] not in s
            s.add(d['method'])
        assert len(seen)==420*5 and all(x==names for x in seen.values())
        for key in groups:
            if key[0]=='pools' and key[2]!='clean':
                assert all((key[1:4],j) in seen for j in range(5))
    jobs=[]
    for idx,(key,t) in enumerate(sorted(groups.items())):
        nset=set(t.values())
        assert len(nset)==1
        n=nset.pop();start=100 if key[0]=='recheck' else 0
        assert all(trials[key,j]==set(t) for j in range(start,start+n))
        target=set(t)
        if key[0]=='pools' and key[2]!='clean':
            target.update((m,0) for m in SHADOW)
            target.update((m,300) for m in TREE)
        jobs.append((idx,key,start+n,start+30,tuple(sorted(target))))
    assert len(trials)==sum(30-(j[3]-j[2]) for j in jobs)
    return jobs

def cell_path(job):
    return OUT/'cells'/f'{job[0]:03}_{job[1][0]}.csv.gz'
def parse_results(job):
    path=cell_path(job)
    if not path.exists():return [],set()
    with gzip.open(path,'rt',encoding='utf8',newline='') as f:
        rows=list(csv.DictReader(f))
    reps=defaultdict(set)
    for d in rows:
        r=int(d['rep'])
        assert metadata(d)==job[1] and job[2]<=r<job[3] and int(d['seed'])==numseed(r)
        assert methods(d) not in reps[r]
        reps[r].add(methods(d))
    assert all(set(job[4])==v for v in reps.values())
    return rows,set(reps)

def init():
    global np,e,design,fb,generate_more,run_rf,metrics,bf_score
    import numpy as np, engine as e, design, feature_bench as fb
    from broaden import generate_more
    from baseline.run import metrics
    from baseline.dispersion import bf_score
    from rf import run_rf

def original(key,rep,wanted):
    suite,panel,kind,level,n,p,k=key
    idx=int(level.split('/')[0])
    spec=design.grid()[idx]
    assert (panel,kind,float(level.split('/')[1]),int(n),int(p),int(k))==spec[:6]
    X,S,proxy,act=design.make(*spec[:6],rep)
    seed=numseed(rep)
    tie=np.random.default_rng(seed+107).random(X.shape[1])
    n=len(X)//2
    values={};out=[];reused=0
    # Two text experiments already have RF/KS/Welch reps 20-29 in baseline/raw.
    path=ROOT/'baseline'/'raw'/f'main_{idx:03}_{rep:03}_150.json'
    if path.exists():
        d=json.loads(path.read_text())
        assert d['idx']==idx and d['rep']==rep and d['seed']==seed
        assert d['support']==S.tolist() and d['altered']==act.tolist()
        values=d['scores']
        prop=d['split'];domain=d['domain_auc'];reused=len(values)
    else:
        sc,pred=run_rf(X,seed,150)
        prop=float((sc['RF-MDI'][S]>0).mean())
        domain=float((e.rankdata(pred)[n:].sum()-n*(n+1)/2)/n**2)
        sc.update(e.marginal(X))
        values={m:metrics(s,S,proxy,tie) for m,s in sc.items()}
    if 'MMD' not in values:
        values['MMD']=metrics(e.fast_mmd(X[:n],X[n:]).round(14),S,proxy,tie)
    if ('BF',0) in wanted:
        values['BF']=metrics(bf_score(X),S,proxy,tie)
    for name,m in values.items():
        out.append(dict(method='MMD-LOCO' if name=='MMD' else name,
            trees=150 if name in ('RF-OOB','RF-MDI') else 0,
            f1=m['f1'],hits=m['hits'],auc=m['auc'],frac=m['frac_f1'],zeros=m['zeros'],
            adjusted=(m['f1']-len(S)/X.shape[1])/(1-len(S)/X.shape[1]),
            split=prop if name=='RF-OOB' else None,domain_auc=domain if name=='RF-OOB' else None))
    return X,S,int(np.count_nonzero(act)),out,reused

def extended(key,rep,wanted):
    part,panel,kind,level=key[:4]
    task=('pools' if part=='recheck' else part,panel,kind,level)
    make=generate_more if part in ('modal','sensitivity','stress') else e.data
    X,S,seed,*actual=make(task,rep)
    assert seed==numseed(rep)
    X=np.ascontiguousarray(X,dtype='f')
    n,p=len(X)//2,X.shape[1]
    tie=np.random.default_rng(seed+107).random(p)
    tree=tuple(t for m,t in wanted if m=='RF-OOB')
    out=e.all_scores(X,S,seed,trees=tree,corr=('CorrMax',0) in wanted,hsic=('HSIC1',0) in wanted)
    for row in out:
        if row['method']=='MMD':row['method']='MMD-LOCO'
    def add(name,v,trees=0):
        out.append(dict(method=name,trees=trees,**e.measure(v,S,tie)))
    if ('FSL-Net-NP',0) in wanted:
        from fsl_port import predict
        try:
            import fsl_cpu
            fsl_cpu.enable()
        except (ImportError,OSError):
            pass
        add('FSL-Net-NP',predict(X[:n],X[n:]))
    if part=='pools' and kind!='clean':
        from cross import aux
        for name,v in aux(X,S,seed,'shadow').items():add(name,v)
        _,_,scores=e.forest(X,S,seed+1,trees=(300,))[0]
        for name,v in scores.items():add(name+'-300',v,300)
    if part=='bridge':
        from cross import aux
        for mode in ('shadow','boruta','datafix'):
            for name,v in aux(X,S,seed,mode).items():add(name,v)
    return X,S,actual[0] if actual else None,out,0

def run_trial(item):
    job,rep=item
    idx,key,_,_,allowed=job
    start=time.monotonic()
    try:
        routine=original if key[0]=='original' else extended
        X,S,edited,rows,reused=routine(key,rep,allowed)
        assert X.shape==(2*int(key[4]),int(key[5])) and len(S)==int(key[6])
        assert np.isfinite(X).all() and len(set(S))==len(S)
        assert tuple(sorted(methods(row) for row in rows))==allowed
        for row in rows:
            row.update(zip(IDENT,key))
            row.update(rep=rep,seed=numseed(rep),edited_k=edited)
            if int(key[6])<int(key[5]):
                assert all(0<=row[v]<=1 for v in ('f1','frac','auc'))
            else:assert row['f1'] is None and row['auc'] is None
        return idx,rep,time.monotonic()-start,rows,reused,None
    except Exception:
        return idx,rep,time.monotonic()-start,None,0,traceback.format_exc()

def main(args):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'cells').mkdir(exist_ok=True)
    lock=(OUT/'run.lock').open('a+')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('Archive runner already active. Read night/arch/status.json for progress.')
    pid=os.getpid()
    lock.seek(0);lock.truncate();lock.write(str(pid)+'\n');lock.flush()
    jobs=plan()
    with open(RESULTS/'replicates.csv') as f:fields=next(csv.reader(f))
    prior=sum(30+b-c for _,_,b,c,_ in jobs)
    target=30*len(jobs);planned=target-prior
    done={}
    states=[]
    for job in jobs:
        idx,key,a,b,w=job
        _,done[idx]=parse_results(job)
        states.append(dict(id=idx,**dict(zip(IDENT,key)),first_missing=a,stop_exclusive=b,
                      methods='|'.join(f'{m}@{n}' for m,n in w),file=cell_path(job).name))
    atomic(OUT/'plan.csv',as_csv(list(states[0]),states))
    pending=[]
    for r in range(30):
        group=[(job,job[2]+r) for job in jobs if job[2]+r<job[3] and job[2]+r not in done[job[0]]]
        random.Random(7963+r).shuffle(group)
        pending.extend(group)
    if args.suites:pending=[x for x in pending if x[0][1][0] in args.suites.split(',')]
    if args.limit:pending=pending[:args.limit]
    first=stamp();start=time.monotonic();active=Counter();elapsed=Counter()
    by_suite=Counter();need=Counter();reused=0;total_errors=0
    for i,key,a,b,_ in jobs:
        by_suite[key[0]]+=len(done[i]);need[key[0]]+=b-a
    old_count=sum(by_suite.values())
    def progress(state):
        count=sum(by_suite.values())
        result=dict(state=state,pid=pid,workers=args.jobs,started=first,updated=stamp(),settings=len(jobs),
                 target_trials=target,prior_trials=prior,additional_needed=planned,additional_done=count,
                 remaining=planned-count,completed_trials=prior+count,completed_settings=sum(len(done[i])==b-a for i,_,a,b,_ in jobs),
                 this_run=count-old_count,this_run_errors=total_errors,this_run_reused_scores=reused,
                 runtime_s=round(time.monotonic()-start,2),by_suite={s:dict(done=by_suite[s],needed=need[s],
                 this_run=active[s],elapsed_worker_s=round(elapsed[s],3)) for s in sorted(need)})
        atomic(OUT/'status.json',json.dumps(result,indent=2).encode())
        if state!='running' or (count-old_count)%100==0:print(stamp(),state,count,'/',planned,'errors',total_errors,flush=True)
    if args.plan_only:
        progress('planned');return
    progress('running')
    def stop(*_):raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,stop)
    pool=None
    try:
        if args.jobs==1:
            init();iterator=map(run_trial,pending)
        else:
            pool=mp.get_context('spawn').Pool(args.jobs,initializer=init)
            iterator=pool.imap_unordered(run_trial,pending,chunksize=1)
        for idx,r,secs,rows,used,error in iterator:
            job=jobs[idx];suite=job[1][0]
            elapsed[suite]+=secs
            if error:
                with (OUT/'errors.jsonl').open('a') as f:
                    print(json.dumps(dict(at=stamp(),id=idx,setting=job[1],rep=r,seed=numseed(r),trace=error)),file=f)
                total_errors+=1
                print('Error',idx,r,error.splitlines()[-1],flush=True)
                progress('running');continue
            old,reps=parse_results(job)
            assert r not in reps and reps==done[idx]
            buf=as_csv(fields,old+rows)
            atomic(cell_path(job),gzip.compress(buf,compresslevel=3,mtime=0))
            done[idx].add(r);active[suite]+=1;by_suite[suite]+=1;reused+=used
            progress('running')
            if (OUT/'PAUSE').exists():
                (OUT/'PAUSE').unlink()
                break
        state='complete' if sum(by_suite.values())==planned else ('errors' if total_errors else 'paused')
        progress(state)
        if total_errors:raise SystemExit(1)
    except KeyboardInterrupt:
        progress('paused')
    except Exception:
        progress('failed');raise
    finally:
        if pool:pool.terminate();pool.join()
        lock.close()
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--jobs',type=int,default=1)
    ap.add_argument('--limit',type=int)
    ap.add_argument('--suites',help='optional comma-separated archive suites')
    ap.add_argument('--plan-only',action='store_true')
    args=ap.parse_args()
    if args.jobs<1 or (args.limit is not None and args.limit<1):ap.error('counts must be positive')
    main(args)

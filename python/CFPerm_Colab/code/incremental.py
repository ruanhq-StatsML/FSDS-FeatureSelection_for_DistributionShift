"""Process the first R main-grid replicates in order. The monitor never fits models."""
import argparse
import fcntl
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import sys
import time

from run import np, grid, STAGES, atomic, run_one, seeds
from status import inspect
from summarize import design, wilson
import pandas as pd

limit, B, ids = STAGES["main"]
tests = ("sum","max","summax","Q")
columns = ("SUM","MAX","SUMMAX","Q")
root = Path("main")
out = root/"incremental"


def save(frame, path):
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def read_one(f, i, r):
    seed = seeds(i, r, "main")
    inspect(f, "main", B, i, r, seed, {})
    row = dict(**design(i), rep=r, n_perm=B, alpha=.05, **{"seed_"+k:v for k,v in seed.items()})
    with np.load(f, allow_pickle=False) as a:
        u = a["tau0"]
        row.update(MSE=float(np.mean((u-a["truth"])**2)), Q=float(np.mean(u**2)),
                   level_sq=float(u.mean()**2), H=float(u.var()), cpu_seconds=float(a["cpu_seconds"]))
        for k,t in zip(tests,columns):
            row["p_"+t] = float(a["p_"+k])
            row["reject_"+t] = int(a["rej_"+k])
        for k in ("rej_alter","rej_whole"):
            row[k] = int(a[k])
    return row


def summarize(frame, R):
    subset = frame[frame.rep<=R]
    assert len(subset)==len(ids)*R and not subset.duplicated(["grid_id","rep"]).any()
    rows = []
    for i,g in subset.groupby("grid_id"):
        assert sorted(g.rep)==list(range(1,R+1))
        row = dict(**design(int(i)), R=R, n_perm=B, alpha=.05)
        for key in ("MSE","Q","level_sq","H","rej_alter","rej_whole"):
            row[key] = g[key].mean()
        row["MSE_se"] = g.MSE.sem()
        for t in columns:
            d = wilson(int(g["reject_"+t].sum()),R)
            row[t if t!="Q" else "Q_rate"] = d["rate"]
            for key in ["k","lo","hi","mcse"]: row[t+"_"+key] = d[key]
        rows.append(row)
    return pd.DataFrame(rows)


def update(target, cache):
    failed = list((root/"failed").glob("*.json"))
    if failed:
        atomic(out/"alert.json",dict(reason="Review failed checkpoints",files=[str(x) for x in failed]))
        raise RuntimeError(str(failed))
    files = sorted((root/"raw").glob("s*_r*.npz"))
    changed = not cache
    for f in files:
        i,r = int(f.stem[1:3]),int(f.stem.split("_r")[1])
        if r>target: continue
        if i not in ids or r<1: raise ValueError(f)
        stamp = (f.stat().st_size, f.stat().st_mtime_ns)
        if (i,r) in cache:
            if stamp!=cache[i,r][0]: raise RuntimeError(f"Checkpoint changed: {f}")
            continue
        try:
            cache[i,r] = (stamp,read_one(f,i,r))
        except Exception as e:
            atomic(out/"alert.json",dict(grid_id=i,rep=r,seeds=seeds(i,r,"main"),reason=repr(e)))
            raise
        changed=True
    if not all((root/"raw"/f"s{i:02}_r{r:03}.npz").exists() for i,r in cache):
        raise RuntimeError("A complete checkpoint disappeared")
    n = next((r-1 for r in range(1,target+1) if any((i,r) not in cache for i in ids)), target)
    if changed:
        frame = pd.DataFrame([cache[k][1] for k in sorted(cache)])
        if len(frame): save(frame,out/"validated.csv")
        counts=[dict(grid_id=i,setting=grid[i][0],strength=grid[i][1],
                     valid=sum((i,r) in cache for r in range(1,target+1)),
                     common_R=n,target_R=target) for i in ids]
        save(pd.DataFrame(counts),out/"coverage.csv")
        for r in range(1,n+1):
            path=out/f"R{r:03}.csv"
            if path.exists() and r<n: continue
            summary = summarize(frame,r)
            save(summary,path)
            if r==n: save(summary,out/"latest.csv")
        state=dict(target_R=target,common_R=n,valid=len(cache),expected=len(ids)*target,
                   labelings=len(cache)*(B+1),remaining=len(ids)*target-len(cache),
                   next_rep=n+1 if n<target else None,
                   next_rep_pending=[i for i in ids if (i,n+1) not in cache] if n<target else [],
                   summary=f"R{n:03}.csv" if n else None)
        atomic(out/"progress.json",state)
        print(json.dumps(state),flush=True)
    return n


def run(args):
    code=Path(__file__).resolve().parent
    cache={}
    n=update(args.target,cache)
    if args.mode=="audit" or n==args.target: return
    if args.mode=="watch":
        while n<args.target:
            time.sleep(args.seconds)
            n=update(args.target,cache)
        return
    rounds=range(max(n+1,args.first),args.last+1)
    if not any((i,r) not in cache for r in rounds for i in ids):
        print("Requested rounds already validated. Skipped all fits.")
        return
    scripts=[] if args.sklearn else [code/"native/build.py"]
    for script in scripts+[code/"test_rf.py"]:
        subprocess.run([sys.executable,str(script)],check=True)
    now=time.time()
    atomic(root/f"run_{int(now)}.json",dict(stage="main",R=limit,milestone=args.target,
           grid_ids=ids,n_perm=B,workers=args.jobs,start=now,master=20261221,native=not args.sklearn,first=args.first,last=args.last))
    with ProcessPoolExecutor(args.jobs) as pool, (root/"events.jsonl").open("a") as log:
        for r in rounds:
            missing=[i for i in ids if (i,r) not in cache]
            for j in range(0,len(missing),args.jobs):
                batch={i:pool.submit(run_one,root,"main",i,r,not args.sklearn) for i in missing[j:j+args.jobs]}
                for i,job in batch.items():
                    try: msg=job.result()
                    except Exception as e:
                        msg=dict(grid_id=i,rep=r,status="failed",reason=repr(e),seeds=seeds(i,r,"main"),b=None)
                        path=root/"failed"/f"s{i:02}_r{r:03}.json"
                        if not path.exists(): atomic(path,msg)
                    print(json.dumps(dict(msg,end=time.time())),file=log,flush=True)
                n=update(args.target,cache)
            if not all((i,r) in cache for i in ids): raise RuntimeError("Incomplete round")
    if n==args.target:
        dest=root/f"results_R{args.target:03}"
        subprocess.run([sys.executable,str(code/"results.py"),"--stage","main","--R",str(n),"--out",str(dest)],check=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["audit","watch","run"])
    p.add_argument("--target",type=int,default=100)
    p.add_argument("--first",type=int,default=1)
    p.add_argument("--last",type=int)
    p.add_argument("--sklearn",action="store_true")
    p.add_argument("--jobs",type=int,default=9)
    p.add_argument("--seconds",type=int,default=30)
    args=p.parse_args()
    if args.last is None: args.last=args.target
    if not 1<=args.first<=args.last<=args.target<=limit or min(args.jobs,args.seconds)<1: p.error("Invalid target, jobs or seconds")
    for path in (out,root/"raw",root/"failed"): path.mkdir(parents=True,exist_ok=True)
    if args.mode=="run":
        lock=(root/"run.lock").open("a")
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    writer=(out/"publish.lock").open("a")
    fcntl.flock(writer,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run(args)

"""One fixed owner per Monte Carlo round. Skips only validated, complete datasets."""
import os
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
import argparse
import fcntl
import json
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

from merge_results import HERE, IDS, ROUNDS, PLAN, key, filename, ingest, validate
from run import run_one, atomic, seeds
from shard import worker_cap


def run(a):
    root=a.out.resolve()
    code=HERE/"code"
    reps=ROUNDS[a.role]
    for folder in ("raw","failed"): (root/folder).mkdir(parents=True,exist_ok=True)
    lock=(root/"run.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if list((root/"failed").glob("*.json")):
        raise RuntimeError("Existing failure flags require review. No fitting attempted.")
    meta=root/"assignment.json"
    assignment=dict(role=a.role,plan=PLAN,stage="main",master=20261221,tag=2,n_perm=999,alpha=.05)
    if meta.exists() and json.loads(meta.read_text())!=assignment:
        raise ValueError("This directory belongs to a different assignment")
    atomic(meta,assignment)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        work=Path(tmp)
        new,_,errors=ingest(a.resume,root,work,allowed=set(reps))
        if errors:
            atomic(root/"failed"/"import.json",dict(reason="Conflicting or failed import",details=errors))
            raise ValueError("Check failed/import.json. No fits were submitted.")
        for k in new: (work/"raw"/filename(k)).replace(root/"raw"/filename(k))
    saved=set()
    for f in (root/"raw").glob("*.npz"):
        i,r=key(f.name)
        if r not in reps: continue
        validate(f,i,r)
        saved.add((i,r))
    tasks=[(i,r) for r in reps for i in IDS if (i,r) not in saved]
    total=len(reps)*len(IDS)
    initial=len(saved)
    failed=0
    cpu,cap=worker_cap()
    jobs=min(cap,a.jobs,len(tasks) or 1)
    def report(state):
        info=dict(role=a.role,stage="main",expected=total,valid=len(saved),failed=failed,
                  remaining=total-len(saved)-failed,initial=initial,new=len(saved)-initial,
                  complete_reps=[r for r in reps if all((i,r) in saved for i in IDS)],
                  next_key=next(([i,r] for i,r in tasks if (i,r) not in saved),None),
                  n_perm=999,workers=jobs,status=state)
        atomic(root/"progress.json",info)
        print(json.dumps(info),flush=True)
    if not tasks or a.verify:
        report("complete" if not tasks else "verified")
        return
    planned=tasks[:a.limit or None]
    report("ready")
    if not a.sklearn: subprocess.run([sys.executable,code/"native/build.py"],check=True)
    subprocess.run([sys.executable,code/"test_rf.py"],check=True)
    start=time.time()
    deadline=time.monotonic()+60*a.minutes if a.minutes else float("inf")
    atomic(root/f"run_{time.time_ns()}.json",dict(assignment,start=start,workers=jobs,
        available_cpu=cpu,native=not a.sklearn,rep_order=reps,grid_ids=list(IDS),limit=a.limit,minutes=a.minutes))
    with ProcessPoolExecutor(jobs) as pool, (root/"events.jsonl").open("a") as events:
        for r in reps:
            batch=[k for k in planned if k[1]==r]
            active={}
            while batch or active:
                while batch and not failed and len(active)<jobs and time.monotonic()<deadline:
                    i,rep=batch.pop(0)
                    active[pool.submit(run_one,root,"main",i,rep,not a.sklearn)]=(i,rep)
                if not active: break
                for f in wait(active,return_when=FIRST_COMPLETED).done:
                    k=active.pop(f)
                    try:
                        msg=f.result()
                        if msg["status"]=="failed": raise ValueError(msg["reason"])
                        validate(root/"raw"/filename(k),*k)
                        saved.add(k)
                    except Exception as e:
                        failed+=1
                        marker=root/"failed"/(Path(filename(k)).stem+".json")
                        if not marker.exists():
                            atomic(marker,dict(status="failed",stage="main",grid_id=k[0],rep=k[1],
                                               seeds=seeds(*k,"main"),b=None,reason=repr(e)))
                        msg=json.loads(marker.read_text())
                    print(json.dumps(dict(msg,end=time.time())),file=events,flush=True)
                    report("failed" if failed else "running")
            if failed: raise SystemExit("Check failed/. Stopped without retry or substitution.")
            if time.monotonic()>=deadline: break
    report("complete" if len(saved)==total else "paused")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role",choices=list(PLAN),default="local")
    p.add_argument("--out",type=Path)
    p.add_argument("--resume",type=Path,action="append",default=[])
    p.add_argument("--jobs",type=int,default=9)
    p.add_argument("--minutes",type=float,default=0)
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--verify",action="store_true")
    p.add_argument("--sklearn",action="store_true")
    a=p.parse_args()
    if a.jobs<1 or min(a.limit,a.minutes)<0: p.error("Invalid jobs, minutes or limit")
    a.out=a.out or Path("CFPerm_MC100_"+a.role)
    run(a)

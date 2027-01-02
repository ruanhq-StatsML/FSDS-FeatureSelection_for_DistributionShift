"""One job per dataset, deterministic restart, one immutable checkpoint per fit."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import json
from pathlib import Path
import time
import traceback

import numpy as np
from CFPerm_AB import STAGES, DGP, DGPs, grid, seeds, baseline
from CFPerm_vimp_combined import cfperm_feature_pvals_with_alter


def atomic(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n")
    tmp.replace(path)


def run_one(root,stage,i,r,native):
    start=time.time()
    c0=time.process_time()
    name,d=grid[i]
    B=STAGES[stage][1]
    s=seeds(i,r,stage)
    info=dict(stage=stage,grid_id=i,setting=name,strength=d,rep=r,seeds=s,
              start=start,b=None,n_perm=B,native=native)
    key=f"s{i:02}_r{r:03}"
    f=root/"raw"/(key+".npz")
    fail=root/"failed"/(key+".json")
    if fail.exists():
        return json.loads(fail.read_text())
    try:
        if f.exists():
            with np.load(f) as z:
                assert z["stage"]==stage and z["scores"].shape==(B+1,24)
                assert all(z["seed_"+k]==v for k,v in s.items())
            return dict(status="kept",grid_id=i,rep=r)
        kw=DGPs[name](d)
        df=DGP(**kw,seed=s["data"])
        X=df.iloc[:,:20].to_numpy()
        w=df["T"].to_numpy()
        star=np.random.default_rng(s["star"]).normal(size=(1000,20))
        truth=kw.get("mean_shift",0)+star@(kw.get("beta1",baseline(20))-baseline(20))
        res=cfperm_feature_pvals_with_alter(X,df.Y,w,np.ones(20),vimp="permucate",n_perm=B,
                model_e="rf_classifier",streams=s,native=native,monitor=info)
        assert np.array_equal(res.pop("imp"),res["scores"][0,:20])
        assert np.array_equal(res.pop("perm_imp"),res["scores"][1:,:20].T)
        assert res["scores"].shape==(B+1,24)
        for k in ("p_sum","p_max","p_summax","p_Q"):
            assert 0<res[k]<=1
        tmp=f.with_suffix(".tmp")
        with tmp.open("wb") as g:
            np.savez_compressed(g,**res,stage=stage,epsilon=1,truth=truth,model_e="rf_classifier",
                grid_id=i,rep=r,n_perm=B,start=start,end=time.time(),cpu_seconds=time.process_time()-c0,
                **{"seed_"+k:v for k,v in s.items()})
        tmp.replace(f)
        return dict(status="valid",grid_id=i,rep=r,seconds=round(time.time()-start,3))
    except Exception as exc:
        info.update(status="failed",reason=repr(exc),trace=traceback.format_exc(),end=time.time())
        atomic(fail,info)
        return info


def main():
    a=argparse.ArgumentParser()
    a.add_argument("--stage",choices=list(STAGES),required=True)
    a.add_argument("--out",type=Path)
    a.add_argument("--jobs",type=int,default=9)
    a.add_argument("--sklearn",action="store_true")
    args=a.parse_args()
    stage=args.stage
    root=args.out or Path(stage)
    R,B,ids=STAGES[stage]
    for sub in ("raw","failed"):
        (root/sub).mkdir(parents=True,exist_ok=True)
    if list((root/"failed").glob("*.json")):
        raise SystemExit("Existing failure records require review. No job submitted.")
    jobs=iter((i,r) for r in range(1,R+1) for i in ids)
    cfg=dict(stage=stage,R=R,n_perm=B,grid_ids=ids,workers=args.jobs,native=not args.sklearn,
             start=time.time(),available_cpu=os.cpu_count(),master=20261221)
    atomic(root/f"run_{int(cfg['start'])}.json",cfg)
    active={}
    done=0
    failures=0
    print(json.dumps(cfg),flush=True)
    with ProcessPoolExecutor(args.jobs) as pool, (root/"events.jsonl").open("a") as log:
        while True:
            while len(active)<args.jobs and failures<2:
                task=next(jobs,None)
                if task is None: break
                i,r=task
                h=pool.submit(run_one,root,stage,i,r,not args.sklearn)
                active[h]=task
            if not active: break
            finished,_=wait(active,return_when=FIRST_COMPLETED)
            for h in finished:
                i,r=active.pop(h)
                try:
                    msg=h.result()
                except Exception as e:
                    msg=dict(status="failed",reason=repr(e),grid_id=i,rep=r,seeds=seeds(i,r,stage),b=None)
                    atomic(root/"failed"/f"s{i:02}_r{r:03}.json",msg)
                    failures=2
                done+=1
                failures+=int(msg["status"]=="failed")
                msg.update(end=time.time(),done=done)
                print(json.dumps(msg),file=log,flush=True)
                print(f"{time.time()-cfg['start']:.1f}s {done}/{len(ids)*R} grid={i} rep={r} {msg['status']}",flush=True)
                if failures>=2:
                    print("Paused new submissions after recurring failures. Review failed/.",flush=True)
    if failures:
        raise SystemExit("Failed datasets remain flagged. No retry and no replacement.")


if __name__=="__main__":
    main()

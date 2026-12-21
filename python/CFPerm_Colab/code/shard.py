"""Run a deterministic, resumable part of the A/B experiment on a notebook CPU."""
import argparse
import fcntl
import json
import math
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
import shutil
import time

from run import STAGES, atomic, np, run_one, seeds
from status import inspect


def worker_cap():
    cpu = os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        cpu = min(cpu, len(os.sched_getaffinity(0)))
    cg = Path("/sys/fs/cgroup")
    try:
        quota, period = (cg/"cpu.max").read_text().split()
        cpu = min(cpu, max(1, int(quota)//int(period)))
    except (OSError, ValueError):
        pass
    ram = []
    try:
        line = next(x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:"))
        ram.append(int(line.split()[1])*1024)
    except (OSError, StopIteration, ValueError):
        pass
    try:
        ram.append(int((cg/"memory.max").read_text()) - int((cg/"memory.current").read_text()))
    except (OSError, ValueError):
        pass
    # Leave 512 MiB for the parent and allow 768 MiB per single-threaded worker.
    slots = max(1, (min(ram)//2**20-512)//768) if ram else cpu
    return cpu, min(cpu, slots)


def validate(path, stage, i, r):
    try:
        inspect(path, stage, STAGES[stage][1], i, r, seeds(i, r, stage), {})
    except Exception as error:
        raise ValueError(f"Invalid checkpoint {path}: {error}") from error


def same_data(a, b):
    with np.load(a, allow_pickle=False) as x, np.load(b, allow_pickle=False) as y:
        fields = set(x.files) - {"start", "end", "cpu_seconds"}
        if set(x.files) != set(y.files) or any(not np.array_equal(x[k], y[k]) for k in fields):
            raise ValueError(f"Conflicting checkpoints {a} and {b}")


def checkpoints(roots, stage, plan, selected):
    copies = {}
    for root in roots:
        if not (root/"raw").is_dir():
            raise ValueError(f"Missing raw/ in {root}")
        fail = next((root/"failed").glob("*.json"), None)
        if fail:
            raise ValueError(f"Failure record requires review: {fail}")
        for cfg in root.glob("run_*.json"):
            if json.loads(cfg.read_text())["stage"] != stage:
                raise ValueError(f"Wrong stage: {cfg}")
        for path in (root/"raw").glob("*.npz"):
            if path.name not in plan:
                raise ValueError(f"Unexpected checkpoint: {path}")
            if path.name in selected:
                copies.setdefault(path.name, []).append(path)
    return copies


def restore(paths, dest, stage, i, r):
    first = paths[0]
    for path in paths:
        validate(path, stage, i, r)
        if path != first:
            same_data(first, path)
    if first != dest:
        temp = dest.with_suffix(".importing")
        try:
            with first.open("rb") as src, temp.open("wb") as out:
                shutil.copyfileobj(src, out)
                out.flush()
                os.fsync(out.fileno())
            validate(temp, stage, i, r)
            if dest.exists():
                raise RuntimeError(f"Concurrent writer: {dest}")
            temp.replace(dest)
        finally:
            temp.unlink(missing_ok=True)


def run(args, root):
    stage, start = args.stage, time.time()
    deadline = time.monotonic() + args.minutes*60 if args.minutes else math.inf
    R, B, ids = STAGES[stage]
    plan = {f"s{i:02}_r{r:03}.npz": (i,r) for r in range(1,R+1) for i in ids}
    selected = {k:v for j,(k,v) in enumerate(plan.items()) if j % args.parts == args.part}
    cpu, cap = worker_cap()
    workers = min(args.jobs or cap, cap, args.limit or len(selected), len(selected))
    cfg = dict(stage=stage,R=R,n_perm=B,grid_ids=ids,workers=workers,native=not args.sklearn,
               start=start,available_cpu=cpu,master=20261221,part=args.part,parts=args.parts,
               limit=args.limit,minutes=args.minutes,replay_only=args.replay_only,
               resume_root=list(map(str,args.resume_root)),requested_jobs=args.jobs)
    atomic(root/f"run_{time.time_ns()}.json",cfg)
    print(json.dumps(cfg),flush=True)
    state = dict(stage=stage,part=args.part,parts=args.parts,start=start,expected=len(selected),
                 reused=0,new=0,failed=0,pending=len(selected),status="running")
    status_path = root/"shard_status.json"
    atomic(status_path,state)
    log = (root/"events.jsonl").open("a")

    def record(msg):
        counter = {"kept":"reused","valid":"new","failed":"failed"}[msg["status"]]
        state[counter] += 1
        state["pending"] -= 1
        done = state["expected"] - state["pending"]
        msg.update(done=done,end=time.time())
        print(json.dumps(msg),file=log,flush=True)
        if counter != "reused" or done%100 == 0:
            print(f"{done}/{len(selected)} grid={msg['grid_id']} rep={msg['rep']} {msg['status']}",flush=True)
            atomic(status_path,state)

    rc = 0
    try:
        sources = checkpoints([root,*args.resume_root],stage,plan,selected)
        missing = []
        for name,(i,r) in selected.items():
            if name not in sources:
                missing.append((i,r))
                continue
            restore(sources[name],root/"raw"/name,stage,i,r)
            record(dict(status="kept",grid_id=i,rep=r))
        jobs = iter(missing[:args.limit or None])
        active = {}
        if missing and not args.replay_only and time.monotonic()<deadline:
            if not args.sklearn:
                from native import cart, sweep
                sweep.kernel()
            with ProcessPoolExecutor(min(workers,len(missing))) as pool:
                while True:
                    while len(active)<workers and not state["failed"] and time.monotonic()<deadline:
                        task = next(jobs,None)
                        if task is None:
                            break
                        i,r = task
                        active[pool.submit(run_one,root,stage,i,r,not args.sklearn)] = task
                    if not active:
                        break
                    for future in wait(active,return_when=FIRST_COMPLETED).done:
                        i,r = active.pop(future)
                        key = f"s{i:02}_r{r:03}"
                        try:
                            msg = future.result()
                            if msg["status"] == "valid":
                                validate(root/"raw"/(key+".npz"),stage,i,r)
                            elif msg["status"] != "failed":
                                raise RuntimeError(f"Unexpected worker result {msg}")
                        except Exception as error:
                            msg = dict(status="failed",grid_id=i,rep=r,seeds=seeds(i,r,stage),
                                       reason=repr(error),b=None)
                            marker = root/"failed"/(key+".json")
                            if not marker.exists():
                                atomic(marker,msg)
                        record(msg)
        if state["failed"]:
            raise RuntimeError("Review failed/. No retries or replacements.")
        if not state["pending"]:
            state["status"] = "complete"
        elif args.replay_only:
            state["status"] = "replay_only"
        elif args.limit and state["new"] == args.limit:
            state["status"] = "paused_limit"
        elif time.monotonic()>=deadline:
            state["status"] = "paused_minutes"
        else:
            raise RuntimeError("Unexplained incomplete run")
    except KeyboardInterrupt:
        state["status"],rc = "interrupted",130
    except Exception as error:
        state.update(status="failed",reason=repr(error))
        rc = 1
    finally:
        log.close()
        state["end"] = time.time()
        atomic(status_path,state)
        print(json.dumps(state),flush=True)
    return rc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=STAGES,required=True)
    p.add_argument("--part",type=int,default=0,help="zero-based shard index")
    p.add_argument("--parts",type=int,default=1)
    p.add_argument("--jobs",type=int,help="worker cap, defaults to available CPUs subject to RAM")
    p.add_argument("--out",type=Path)
    p.add_argument("--limit",type=int,default=0,help="max new draws, 0 for all")
    p.add_argument("--minutes",type=float,default=0,help="stop submitting after this budget, 0 for unlimited")
    p.add_argument("--sklearn",action="store_true")
    p.add_argument("--resume-root",type=Path,action="extend",nargs="+",default=[],help="read-only stage directories")
    p.add_argument("--replay-only",action="store_true",help="validate and import checkpoints without fitting")
    a = p.parse_args()
    R,_,ids = STAGES[a.stage]
    if not 0<=a.part<a.parts<=R*len(ids):
        p.error("require 0 <= part < parts <= number of datasets")
    if (a.jobs is not None and a.jobs<1) or a.limit<0 or a.minutes<0 or not math.isfinite(a.minutes):
        p.error("jobs must be positive and budgets finite and nonnegative")
    root = (a.out or Path(a.stage)).resolve()
    a.resume_root = list(dict.fromkeys(x.resolve() for x in a.resume_root))
    if any(x==root or x in root.parents or root in x.parents for x in a.resume_root):
        p.error("Use disjoint read-only inputs and output. --out resumes itself automatically.")
    for name in ("raw","failed"):
        (root/name).mkdir(exist_ok=True,parents=True)
    with (root/".shard.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            p.error(f"Another shard writer owns {root}")
        return run(a,root)


if __name__=="__main__":
    raise SystemExit(main())

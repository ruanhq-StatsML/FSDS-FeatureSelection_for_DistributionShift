"""Run a contiguous block of main-stage Monte Carlo rounds for the 45-setting A/B grid."""
import os
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
import fcntl
import json
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code"))
from CFPerm_AB import STAGES, grid, seeds
from run import atomic, run_one
from shard import worker_cap
from status import inspect

IDS = list(range(len(grid)))
B = STAGES["main"][1]


def validate(path, i, r):
    inspect(path, "main", B, i, r, seeds(i, r, "main"), {})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--last", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=0)
    p.add_argument("--sklearn", action="store_true")
    a = p.parse_args()
    if not 1 <= a.first <= a.last <= STAGES["main"][0]:
        p.error("Require 1 <= first <= last <= 500")
    if a.jobs < 0:
        p.error("jobs must be nonnegative")

    root = a.out.resolve()
    code = HERE / "code"
    for folder in ("raw", "failed"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    lock = (root / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if list((root / "failed").glob("*.json")):
        raise RuntimeError("Existing failure flags require review. No fitting attempted.")

    assignment = dict(first=a.first, last=a.last, stage="main", master=20261221, tag=2,
                      n_perm=B, alpha=0.05, grid_ids=IDS)
    meta = root / "assignment.json"
    if meta.exists() and json.loads(meta.read_text()) != assignment:
        raise ValueError("This directory belongs to a different assignment")
    atomic(meta, assignment)

    reps = list(range(a.first, a.last + 1))
    saved = set()
    for f in (root / "raw").glob("*.npz"):
        i = int(f.stem[1:3])
        r = int(f.stem.split("_r")[1])
        if r not in reps or i not in IDS:
            continue
        validate(f, i, r)
        saved.add((i, r))
    tasks = [(i, r) for r in reps for i in IDS if (i, r) not in saved]
    total = len(reps) * len(IDS)
    cpu, cap = worker_cap()
    jobs = min(cap, a.jobs or cap, len(tasks) or 1)

    def report(state):
        info = dict(first=a.first, last=a.last, expected=total, valid=len(saved),
                    remaining=total - len(saved), n_perm=B, workers=jobs,
                    available_cpu=cpu, status=state,
                    complete_reps=[r for r in reps if all((i, r) in saved for i in IDS)])
        atomic(root / "progress.json", info)
        print(json.dumps(info), flush=True)

    if not tasks:
        report("complete")
        return
    report("ready")
    if not a.sklearn:
        subprocess.run([sys.executable, str(code / "native" / "build.py")], check=True)
    subprocess.run([sys.executable, str(code / "test_rf.py")], check=True, cwd=code)
    start = time.time()
    atomic(root / f"run_{time.time_ns()}.json", dict(assignment, start=start, workers=jobs,
                                                    available_cpu=cpu, native=not a.sklearn))
    failed = 0
    with ProcessPoolExecutor(jobs) as pool, (root / "events.jsonl").open("a") as events:
        active = {}
        pending = list(tasks)
        while pending or active:
            while pending and not failed and len(active) < jobs:
                i, rep = pending.pop(0)
                active[pool.submit(run_one, root, "main", i, rep, not a.sklearn)] = (i, rep)
            if not active:
                break
            for fut in wait(active, return_when=FIRST_COMPLETED).done:
                key = active.pop(fut)
                try:
                    msg = fut.result()
                    if msg["status"] == "failed":
                        raise ValueError(msg["reason"])
                    validate(root / "raw" / ("s%02d_r%03d.npz" % key), *key)
                    saved.add(key)
                except Exception as exc:
                    failed += 1
                    marker = root / "failed" / ("s%02d_r%03d.json" % key)
                    if not marker.exists():
                        atomic(marker, dict(status="failed", stage="main", grid_id=key[0],
                                            rep=key[1], seeds=seeds(*key, "main"), b=None,
                                            reason=repr(exc)))
                    msg = json.loads(marker.read_text())
                print(json.dumps(dict(msg, end=time.time())), file=events, flush=True)
                report("failed" if failed else "running")
        if failed:
            raise SystemExit("Check failed/. Stopped without retry or substitution.")
    report("complete" if len(saved) == total else "paused")
    print(json.dumps(dict(elapsed_seconds=round(time.time() - start, 1), valid=len(saved))), flush=True)


if __name__ == "__main__":
    main()

"""Resume the original overnight queues on a disjoint shard.

Reads the uploaded checkpoint under runtime/wide/night and writes only new
records into out/shard_XX. Does not modify the checkpoint databases.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sqlite3
import sys
import time
import traceback
import zlib
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent
WIDE = ROOT / "wide"
HARD = WIDE / "night" / "hard"
TREES = WIDE / "night" / "trees"
LARGE = WIDE / "night" / "large"
COMPARE = WIDE / "night" / "compare"


def shard_of(key, nshards):
    raw = json.dumps(key, separators=(",", ":"), ensure_ascii=True).encode()
    return int(hashlib.sha256(raw).hexdigest(), 16) % nshards


def part_of(key, parts):
    """Split one shard across machines. Salted so the part is independent of the shard."""
    raw = b"part|" + json.dumps(key, separators=(",", ":"), ensure_ascii=True).encode()
    return int(hashlib.sha256(raw).hexdigest(), 16) % parts


def connect(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=120)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    return db


def have(db, sql, args):
    return db.execute(sql, args).fetchone() is not None


def setup_paths():
    sys.path[:0] = [str(WIDE), str(HARD), str(TREES), str(WIDE.parent / "methods")]


def ratio_tasks():
    import ratio as D
    base = sqlite3.connect(f"file:{HARD / 'ratio.sqlite'}?mode=ro", uri=True)
    for cell in D.plan_r():
        done = {r for r, in base.execute(
            "SELECT r FROM data WHERE p=? AND n=? AND mechanism=? AND h=? AND scheme=?", cell)}
        for r in range(30):
            if r not in done:
                yield ("ratio",) + tuple(cell) + (r,)
    base.close()


def tree_tasks():
    import treegrid as tg
    base = sqlite3.connect(f"file:{TREES / 'trees.sqlite'}?mode=ro", uri=True)
    for cell in tg.sequence():
        done = {r for r, in base.execute(
            "SELECT r FROM runs WHERE p=? AND n=? AND mechanism=? AND h=? AND scheme=?", cell)}
        for r in range(30):
            if r not in done:
                yield ("trees",) + tuple(cell) + (r,)
    base.close()


def core_sparse_keep(cell, r):
    """A thinner core grid: all widths, all 12 mechanisms, 15 seeds.
    Keep k in {10, 30, 0.4p} and SNR 0.01, 0.1, 1, 10.
    """
    import hard_run as H
    b, k, name, h = cell
    p = H.L.BATCHES[b][0]
    if r >= 15:
        return False
    if h not in (3, 4, 5, 6):
        return False
    if k not in (10, 30, p * 2 // 5):
        return False
    return True


def hard_tasks(mode, core_sparse=False):
    import hard_run as H
    base = sqlite3.connect(f"file:{HARD / 'hard.sqlite'}?mode=ro", uri=True)
    cells = H.original() if mode == "old" else H.plan()
    for cell in cells:
        done = {r for r, in base.execute(
            "SELECT r FROM runs WHERE mode=? AND b=? AND k=? AND name=? AND h=?", (mode, *cell))}
        for r in range(30):
            if r in done:
                continue
            if mode == "core" and core_sparse and not core_sparse_keep(cell, r):
                continue
            yield ("hard", mode, *cell, r)
    base.close()


def large_file_tasks(lane):
    import large as L
    for item in L.schedule(lane):
        if not L.path(*item).exists():
            yield ("large",) + item


def large_slow_tasks(modes):
    import large as L
    base = sqlite3.connect(f"file:{LARGE / 'slow.sqlite'}?mode=ro", uri=True)
    for i in range(L.L):
        for r in range(L.REPS):
            for b in L.batches():
                j = int(L.order(b, r, "forest")[i])
                for lane in modes:
                    if not have(base, "SELECT 1 FROM runs WHERE b=? AND r=? AND j=? AND mode=?", (b, r, j, lane)):
                        yield ("lslow", b, r, j, lane)
    base.close()


def bmatch_tasks():
    base = sqlite3.connect(f"file:{COMPARE / 'bmatch.sqlite'}?mode=ro", uri=True)
    for method in ("RF-Boruta", "BorutaPy"):
        for mech in ("linear", "nonlinear"):
            for r in range(30):
                if not have(base, "SELECT 1 FROM bench WHERE mechanism=? AND rep=? AND method=?", (mech, r, method)):
                    yield ("bmatch", mech, r, method)
    base.close()


def runnable_slow_modes():
    hard_modes = []
    large_modes = []
    # FSL weights are absent from the provided package.
    candidates_hard = ("shadow", "boruta", "datafix", "holdout", "loco", "fixed", "index")
    candidates_large = ("mmd", "hsic", "shadow", "boruta", "datafix", "holdout", "loco", "fixed", "index")
    holdout_ok = True
    fixed_ok = True
    try:
        import xgboost  # noqa: F401
    except Exception:
        holdout_ok = False
    try:
        import torch  # noqa: F401
        import econml  # noqa: F401
    except Exception:
        fixed_ok = False
    for mode in candidates_hard:
        if mode == "holdout" and not holdout_ok:
            continue
        if mode in ("fixed", "index") and not fixed_ok:
            continue
        hard_modes.append(mode)
    for mode in candidates_large:
        if mode == "holdout" and not holdout_ok:
            continue
        if mode in ("fixed", "index") and not fixed_ok:
            continue
        large_modes.append(mode)
    return hard_modes, large_modes


def worker(task, out):
    setup_paths()
    kind = task[0]
    t0 = time.time()
    if kind == "ratio":
        import ratio as D
        cell, r = task[1:6], task[6]
        raw = D.pack(D.runone(cell, r))
        db = connect(out / "ratio.sqlite")
        db.execute("CREATE TABLE IF NOT EXISTS data(p INT,n INT,mechanism TEXT,h INT,scheme TEXT,r INT,record BLOB,PRIMARY KEY(p,n,mechanism,h,scheme,r)) WITHOUT ROWID")
        db.execute("INSERT OR IGNORE INTO data VALUES(?,?,?,?,?,?,?)", (*cell, r, raw))
        db.commit()
        db.close()
    elif kind == "trees":
        import treegrid as tg
        cell, r = task[1:6], task[6]
        raw = tg.D.pack(tg.one(cell, r))
        db = connect(out / "trees.sqlite")
        db.execute("CREATE TABLE IF NOT EXISTS runs(p INT,n INT,mechanism TEXT,h INT,scheme TEXT,r INT,record BLOB,PRIMARY KEY(p,n,mechanism,h,scheme,r)) WITHOUT ROWID")
        db.execute("INSERT OR IGNORE INTO runs VALUES(?,?,?,?,?,?,?)", (*cell, r, raw))
        db.commit()
        db.close()
    elif kind == "hard":
        import hard_run as H
        mode, cell, r = task[1], task[2:6], task[6]
        raw = H.pack(H.assess(cell, r, mode))
        db = connect(out / "hard.sqlite")
        db.execute("CREATE TABLE IF NOT EXISTS runs(mode TEXT,b INT,k INT,name TEXT,h INT,r INT,packed BLOB, PRIMARY KEY(mode,b,k,name,h,r)) WITHOUT ROWID")
        db.execute("INSERT OR IGNORE INTO runs VALUES(?,?,?,?,?,?,?)", (mode, *cell, r, raw))
        db.commit()
        db.close()
    elif kind == "large":
        import numpy as np
        import large as L
        lane, b, r, block = task[1:]
        dest = out / "large" / lane / f"{b:02d}_{r:02d}_{block:03d}.npz"
        if dest.exists() or L.path(lane, b, r, block).exists():
            return task, 0.0
        dest.parent.mkdir(parents=True, exist_ok=True)
        indices = L.order(b, r, lane)
        h = L.partsize(lane)
        js = indices[block * h:block * h + h]
        X, ids, sign, seed = L.base(b, r)
        n = len(X) // 2
        p = X.shape[1]
        tie = np.random.default_rng(seed + 107).random(p)
        arr = np.full((len(js), len(L.METHODS[lane]), len(L.FIELDS)), np.nan, dtype="d")
        if lane == "marginal":
            v = L.marg(X)
        started = time.time()
        for ii, j in enumerate(js):
            S, val, power = L.intervene(X, ids, sign, j)
            if lane == "marginal":
                cols = np.ascontiguousarray(np.vstack((X[:n, S], val)), dtype="f")
                local = L.marg(cols)
                outm = {}
                for name, scores in v.items():
                    whole = scores.copy()
                    whole[S] = local[name]
                    outm[name] = L.measure(whole, S, tie)
            else:
                saved = X[n:, S].copy()
                X[n:, S] = val
                outm = L.one(lane, X, S, seed, tie)
                X[n:, S] = saved
            for jj, name in enumerate(L.METHODS[lane]):
                result = outm[name]
                result["empirical_power"] = power
                arr[ii, jj] = [result.get(k, np.nan) for k in L.FIELDS]
        if not np.isfinite(arr[:, :, :7]).all():
            raise RuntimeError(f"nonfinite {task}")
        tmp = dest.with_suffix(f".{os.getpid()}.tmp")
        with open(tmp, "wb") as w:
            np.savez_compressed(w, indices=js.astype(np.int16), values=arr, seconds=time.time() - started)
        tmp.replace(dest)
    elif kind == "lslow":
        import numpy as np
        import large as L
        b, r, j, lane = task[1:]
        X, S, seed, power = L.materialize(b, r, j)
        tie = np.random.default_rng(seed + 107).random(X.shape[1])
        started = time.time()
        res = L.one(lane, X, S, seed, tie)
        arr = np.array([[res[m].get(k, np.nan) for k in L.FIELDS] for m in L.METHODS[lane]], dtype="<f8")
        arr[:, -1] = power
        if not np.isfinite(arr[:, :7]).all():
            raise RuntimeError(f"nonfinite {task}")
        db = connect(out / "large_slow.sqlite")
        db.execute("CREATE TABLE IF NOT EXISTS runs(b INT,r INT,j INT,mode TEXT,seconds REAL,metrics BLOB,PRIMARY KEY(b,r,j,mode)) WITHOUT ROWID")
        db.execute("INSERT OR IGNORE INTO runs VALUES(?,?,?,?,?,?)", (b, r, j, lane, time.time() - started, zlib.compress(arr.tobytes())))
        db.commit()
        db.close()
    elif kind == "bmatch":
        import ratio as D
        from importlib.machinery import SourceFileLoader
        bmatch = SourceFileLoader("bmatch", str(COMPARE / "bmatch.py")).load_module()
        mech, r, method = task[1:]
        X, S, seed, _, perm = D.generate((10000, 100, mech, 4, "k10"), r)
        sha = hashlib.sha256(X.tobytes() + S.astype("<i8").tobytes()).hexdigest()
        tie = np.random.default_rng(seed + 107).random(X.shape[1])[perm]
        started = time.process_time()
        if method == "RF-Boruta":
            v = bmatch.shadow(X, seed)
        else:
            aux = bmatch.setup_boruta()
            v = aux(X, S, seed, "boruta")["BorutaPy"]
        sec = time.process_time() - started
        z = D.L.measure(v, S, tie)
        db = connect(out / "bmatch.sqlite")
        db.execute("CREATE TABLE IF NOT EXISTS bench(mechanism text,rep int,method text,seed int,sha text,f1 real,frac real,auc real,cpu real,PRIMARY KEY(mechanism,rep,method)) WITHOUT ROWID")
        db.execute("INSERT OR IGNORE INTO bench VALUES(?,?,?,?,?,?,?,?,?)", (mech, r, method, seed, sha, z["f1"], z["frac"], z["auc"], sec))
        db.commit()
        db.close()
    else:
        raise ValueError(kind)
    return task, time.time() - t0


def already_written(task, out):
    kind = task[0]
    if kind == "ratio":
        path = out / "ratio.sqlite"
        if not path.exists():
            return False
        db = sqlite3.connect(path)
        ok = have(db, "SELECT 1 FROM data WHERE p=? AND n=? AND mechanism=? AND h=? AND scheme=? AND r=?", task[1:])
        db.close()
        return ok
    if kind == "trees":
        path = out / "trees.sqlite"
        if not path.exists():
            return False
        db = sqlite3.connect(path)
        ok = have(db, "SELECT 1 FROM runs WHERE p=? AND n=? AND mechanism=? AND h=? AND scheme=? AND r=?", task[1:])
        db.close()
        return ok
    if kind == "hard":
        path = out / "hard.sqlite"
        if not path.exists():
            return False
        db = sqlite3.connect(path)
        ok = have(db, "SELECT 1 FROM runs WHERE mode=? AND b=? AND k=? AND name=? AND h=? AND r=?", task[1:])
        db.close()
        return ok
    if kind == "large":
        lane, b, r, block = task[1:]
        return (out / "large" / lane / f"{b:02d}_{r:02d}_{block:03d}.npz").exists()
    if kind == "lslow":
        path = out / "large_slow.sqlite"
        if not path.exists():
            return False
        db = sqlite3.connect(path)
        ok = have(db, "SELECT 1 FROM runs WHERE b=? AND r=? AND j=? AND mode=?", task[1:])
        db.close()
        return ok
    if kind == "bmatch":
        path = out / "bmatch.sqlite"
        if not path.exists():
            return False
        db = sqlite3.connect(path)
        ok = have(db, "SELECT 1 FROM bench WHERE mechanism=? AND rep=? AND method=?", task[1:])
        db.close()
        return ok
    return False


def iter_tasks(shard, nshards, queues, core_sparse=False, part=0, parts=1):
    setup_paths()
    hard_modes, large_modes = runnable_slow_modes()
    builders = []
    if "core" in queues:
        builders.append(lambda: hard_tasks("core", core_sparse=core_sparse))
    if "old" in queues:
        builders.append(lambda: hard_tasks("old"))
    if "ratio" in queues:
        builders.append(ratio_tasks)
    if "trees" in queues:
        builders.append(tree_tasks)
    if "forest" in queues:
        builders.append(lambda: large_file_tasks("forest"))
    if "other" in queues:
        builders.append(lambda: large_file_tasks("other"))
    if "hardslow" in queues:
        for mode in hard_modes:
            builders.append(lambda mode=mode: hard_tasks(mode))
    if "largeslow" in queues:
        builders.append(lambda: large_slow_tasks(large_modes))
    if "bmatch" in queues:
        builders.append(bmatch_tasks)
    for build in builders:
        for task in build():
            if shard_of(task, nshards) == shard and part_of(task, parts) == part:
                yield task


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--nshards", type=int, default=24)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=max(1, os.cpu_count() or 1))
    ap.add_argument("--queues", default="core,old,ratio,trees,forest,other,hardslow,largeslow,bmatch")
    ap.add_argument("--core-sparse", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.parts < 1 or not 0 <= args.part < args.parts:
        raise SystemExit("part must satisfy 0 <= part < parts")
    out = Path(args.out) if args.out else ROOT / "out" / f"shard_{args.shard:02d}"
    out.mkdir(parents=True, exist_ok=True)
    queues = [q.strip() for q in args.queues.split(",") if q.strip()]
    log = out / "run.log"
    done = 0
    started = time.time()
    ctx = mp.get_context("fork")
    pending = []
    with ctx.Pool(args.jobs) as pool, log.open("a") as fh:
        def emit(msg):
            line = time.strftime("%H:%M:%S") + " " + msg
            print(line, flush=True)
            fh.write(line + "\n")
            fh.flush()

        emit(f"start shard={args.shard}/{args.nshards} part={args.part}/{args.parts} jobs={args.jobs} queues={','.join(queues)} core_sparse={args.core_sparse}")
        hard_modes, large_modes = runnable_slow_modes()
        emit(f"hardslow={hard_modes} largeslow={large_modes}")
        inflight = []
        for task in iter_tasks(args.shard, args.nshards, queues, core_sparse=args.core_sparse, part=args.part, parts=args.parts):
            if already_written(task, out):
                continue
            inflight.append(pool.apply_async(worker, (task, out)))
            if len(inflight) >= args.jobs * 2:
                item = inflight.pop(0)
                try:
                    finished, sec = item.get()
                    done += 1
                    if done <= 5 or done % 20 == 0:
                        emit(f"done {done} {finished} {sec:.2f}s elapsed {time.time()-started:.0f}s")
                except Exception:
                    emit("ERROR " + traceback.format_exc())
                    raise
            if args.limit and done + len(inflight) >= args.limit:
                break
        for item in inflight:
            finished, sec = item.get()
            done += 1
            emit(f"done {done} {finished} {sec:.2f}s elapsed {time.time()-started:.0f}s")
        emit(f"finished shard wrote_or_replayed_new={done}")


if __name__ == "__main__":
    main()

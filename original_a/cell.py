"""Run one original p/n design locally, without touching the overnight queues."""
import argparse
import contextlib
import csv
import json
import math
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
WIDE = ROOT / "wide"
sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"


def arguments():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p", type=int, default=100, help="feature count (default 100)")
    ap.add_argument("--n", type=int, default=100, help="samples per domain (default 100)")
    ap.add_argument("--scheme", default="k10", choices=["k10", "dense", "dense_energy"])
    ap.add_argument("--dgp", default="linear", help="original mechanism name, e.g. linear, nonlinear, triple, H3")
    ap.add_argument("--snr", type=float, default=.1, help="reference SNR, a power of ten from 1e-5 to 10")
    ap.add_argument("--reps", type=int, default=1, help="target number of seeds starting at r=0 (1–30)")
    ap.add_argument("--panel", default="both", choices=["both", "trees", "ratio"])
    ap.add_argument("--smoke", action="store_true", help="compute from scratch without reading or writing results")
    a = ap.parse_args()
    if not 1 <= a.reps <= 30:
        ap.error("--reps must be between 1 and 30")
    if not __debug__:
        ap.error("The original safety checks require Python without -O.")
    if a.smoke:
        # The original modules normally compile missing kernels on demand.
        needs = [("baseline/path.so", "baseline/path.cpp")]
        if a.panel != "trees":
            needs += [("baseline/mmd_core.so", "baseline/mmd.cpp"), ("hs.so", "hs.cpp")]
        for lib, src in needs:
            if not (WIDE / lib).is_file() or (WIDE / lib).stat().st_mtime < (WIDE / src).stat().st_mtime:
                ap.error(f"Build wide/{lib} with the project setup first. Smoke mode cannot write files.")
    sys.path.insert(0, str(WIDE / "night" / "trees"))
    import treegrid as tg
    d = tg.D
    level = next((i for i, s in enumerate(d.SN) if math.isclose(s, a.snr, rel_tol=1e-12)), None)
    if level is None:
        ap.error(f"--snr must be one of {', '.join(f'{s:g}' for s in d.SN)}")
    if a.dgp not in d.NAMES:
        ap.error("--dgp must be one of " + ", ".join(d.NAMES))
    cell = (a.p, a.n, a.dgp, level, a.scheme)
    if cell not in d.plan_r() or cell not in tg.sequence():
        valid = [p for p, n in d.PANEL if n == a.n]
        ap.error(f"Invalid (p,n). Legal p at n={a.n}: {valid}" if valid else f"Legal n: {d.NS}")
    return a, cell, tg


def validate(rec, cell, r, tg):
    """Match the matrix and true support, then check every shared 150-tree estimate."""
    p, n, m, h, scheme = cell
    k, _ = tg.D.params(cell)
    seed = 2451 + 7919 * r
    arms = ["full"] + [f"{t}_{v}" for v in (20, 50) if (p*v+99)//100 >= k for t in ("W1", "random")]
    a, b = rec.get("ratio"), rec.get("trees")
    if rec["cell"] != list(cell) or rec["r"] != r or not (a or b):
        raise ValueError(f"Invalid local checkpoint at r={r}")
    if a:
        assert a["seed"] == seed and len(a["full"]) == 14
        assert all(len(a[t]) == 4 for t in arms if t != "full")
    if b:
        assert b["seed"] == seed and b["k"] == k and set(b["arms"]) == set(arms)
        for budgets in b["arms"].values():
            assert set(budgets) == set(map(str, tg.BUDGET))
    if a and b:
        assert a["hash"] == b["sha"] and a["energy"] == b["energy"], (cell, r, "data mismatch")
        assert a["full"]["W1"]["hits"] == b["W1_hits"]
        for tag in arms:
            base, replay = a[tag]["RF-OOB"], b["arms"][tag]["150"]
            assert base["kept"] == replay["kept"] / k
            for name in ("d", "hits", "f1", "frac"):
                assert abs(base[name] - replay[name]) < 1e-12, (cell, r, tag, name)
            # Ratio measures positive MDI, trees counts actual split nodes. They
            # need not agree for zero-gain splits. Keep both columns in the CSV.
    return arms


def rows(rec, cell, tg):
    p, n, m, h, scheme = cell
    k, snr = tg.D.params(cell)
    a, b = rec.get("ratio"), rec.get("trees")
    base = dict(p=p, n_per_domain=n, p_over_n=p/n, dgp=m, scheme=scheme, k=k,
                reference_snr=tg.D.SN[h], snr_per_column=snr, observed_energy=(a or b)["energy"],
                r=rec["r"], seed=(a or b)["seed"], matrix_support_sha256=a["hash"] if a else b["sha"])
    for tag in validate(rec, cell, rec["r"], tg):
        # A 150-tree replay supplies coverage for the same observation.
        methods = a[tag] if a else {"RF-OOB": {}}
        for method, v in methods.items():
            budgets = b["arms"][tag] if b and method == "RF-OOB" else {}
            default = 150 if method in ("RF-MDI", "RF-OOB") else (100 if method == "ExtraTrees" else "")
            for nt, z in (budgets or {default: v}).items():
                shared = a and b and method == "RF-OOB" and int(nt) == 150
                ref = v if not budgets or shared else {}
                yield dict(**base, panel="both" if shared else ("trees" if budgets else "ratio"),
                           screen=tag, width=z.get("d", p), method=method, n_trees=nt,
                           hits=z["hits"], f1=z["f1"], fractional_f1=z["frac"],
                           retention=z["kept"]/k if budgets else z.get("kept", 1),
                           coverage=z.get("split") if budgets else None,
                           coverage_given_retained=z.get("split_cond") if budgets else None,
                           mdi_positive_rate=ref.get("split"), auc=ref.get("auc"),
                           domain_auc=ref.get("domain_auc"))


@contextlib.contextmanager
def atomic(path):
    stream = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         newline="", delete=False, suffix=".tmp")
    try:
        with stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(stream.name, path)
    finally:
        Path(stream.name).unlink(missing_ok=True)


def export(folder, cell, tg):
    with atomic(folder / "results.csv") as out:
        writer = None
        for path in sorted(folder.glob("seed_[0-2][0-9].json")):
            rec = json.loads(path.read_text(encoding="utf-8"))
            assert rec["r"] == int(path.stem[-2:])
            for row in rows(rec, cell, tg):
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)


def main():
    a, cell, tg = arguments()
    folder = ROOT / "local_results" / f"p{a.p}_n{a.n}_{a.dgp}_snr1e{cell[3]-5}_{a.scheme}"
    runs = {"ratio": tg.D.runone, "trees": tg.one}
    panels = tuple(runs) if a.panel == "both" else (a.panel,)
    print(f"{cell}  k={tg.D.params(cell)[0]}  panel={a.panel}  target={a.reps}  smoke={a.smoke}", flush=True)
    with contextlib.ExitStack() as stack:
        if not a.smoke:
            import fcntl
            folder.mkdir(exist_ok=True, parents=True)
            lock = stack.enter_context((folder / ".lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX)
        for r in range(a.reps):
            path = folder / f"seed_{r:02d}.json"
            rec = {"cell": list(cell), "r": r}
            if not a.smoke and path.exists():
                rec = json.loads(path.read_text(encoding="utf-8"))
                validate(rec, cell, r, tg)
            todo = [key for key in panels if key not in rec]
            for key in todo:
                rec[key] = runs[key](cell, r)
            data = list(rows(rec, cell, tg))
            if not a.smoke:
                if todo:
                    with atomic(path) as out:
                        json.dump(rec, out, default=lambda obj: obj.item(), allow_nan=False)
                export(folder, cell, tg)
            rf = next(z for z in data if z["screen"] == "full" and z["method"] == "RF-OOB" and int(z["n_trees"]) == 150)
            print(f"r={r:02d} seed={rf['seed']} {','.join(todo) or 'cached'}  "
                  f"paired150={'PASS' if rf['panel']=='both' else 'n/a'}  "
                  f"full RF-OOB F1={rf['f1']:.4f}  rows={len(data)}", flush=True)
        print("PASS (no results written)" if a.smoke else str(folder / "results.csv"))


if __name__ == "__main__":
    main()

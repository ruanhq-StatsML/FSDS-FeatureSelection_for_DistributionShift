"""Dimension sensitivity for the CFPerm A/B design.

Keeps n0=n1=500, the sklearn random-forest learner, n_perm_cate=50, alpha=0.05,
and the same tests. The native kernel is fixed at p=20, so every p, including 20,
uses native=False. Seeds use tag 3 and do not reuse the main Monte Carlo streams.
"""
import os
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code"))

P_GRID = (20, 50, 100, 200, 500)
# High-strength cells that separate the mechanisms already aligned at p=20.
CELLS = (
    ("N0", None),
    ("A1", 2.0),
    ("A2", 2.0),
    ("A3", 2.0),
    ("A4", 2.0),
    ("A5", 2.0),
    ("B1", 2.0),
    ("B2", 2.0),
    ("B3", 2.0),
    ("B4", 3.0),
    ("B5", 3.0),
    ("B6", 3.0),
)
MASTER = 20261221


def cell_id(setting, strength):
    return f"{setting}_{'na' if strength is None else str(strength).replace('.', 'p')}"


def seeds(p, setting, strength, rep):
    tag = CELLS.index((setting, strength))
    streams = np.random.SeedSequence([MASTER, 3, int(p), int(tag), int(rep)]).spawn(6)
    names = ("data", "star", "split", "labels", "fit", "inner")
    return {k: int(s.generate_state(1, dtype=np.uint64)[0]) % (2**32 if k == "fit" else 2**52)
            for k, s in zip(names, streams)}


def truth_on_star(p, setting, strength, star):
    from CFPerm_AB import baseline, configs
    kw = configs(p)[setting](strength)
    beta0 = baseline(p)
    beta1 = kw.get("beta1", beta0)
    return kw.get("mean_shift", 0) + star @ (np.asarray(beta1) - beta0)


def run_one(job):
    p, setting, strength, rep, n_perm, out = job
    out = Path(out)
    stem = f"p{p}_{cell_id(setting, strength)}_r{rep:03d}"
    dest = out / "raw" / f"{stem}.json"
    if dest.exists():
        return dict(status="kept", stem=stem)
    from CFPerm_AB import DGP, configs
    from CFPerm_vimp_combined import cfperm_feature_pvals_with_alter

    s = seeds(p, setting, strength, rep)
    kw = configs(p)[setting](strength)
    df = DGP(p=p, seed=s["data"], **kw)
    X = df.iloc[:, :p].to_numpy()
    star = np.random.default_rng(s["star"]).normal(size=(1000, p))
    truth = truth_on_star(p, setting, strength, star)
    t0 = time.time()
    try:
        res = cfperm_feature_pvals_with_alter(
            X, df.Y.to_numpy(), df["T"].to_numpy(), n_perm=n_perm, model_e="rf_classifier",
            streams=s, native=False)
    except Exception as exc:
        fail = out / "failed" / f"{stem}.json"
        fail.write_text(json.dumps(dict(stem=stem, error=repr(exc), trace=traceback.format_exc())) + "\n")
        return dict(status="failed", stem=stem, error=repr(exc))
    tau = np.asarray(res["tau0"], float)
    scores = np.asarray(res["scores"], float)
    V = scores[0, :p]
    signed = scores[:, :p].sum(axis=1)
    p_signed = float((1 + np.sum(signed[1:] >= signed[0])) / signed.size)
    order = np.argsort(-np.abs(V))
    row = dict(
        p=int(p), setting=setting, strength=strength, rep=int(rep), n_perm=int(n_perm),
        native=False, seconds=round(time.time() - t0, 3),
        Q=float(np.mean(tau ** 2)), level_sq=float(tau.mean() ** 2), H=float(tau.var()),
        MSE=float(np.mean((tau - truth) ** 2)), truth_Q=float(np.mean(truth ** 2)),
        tau_mean=float(tau.mean()), psi_var=float(np.var(res["pseudo"])),
        e_sd=float(np.std(res["propensity"])),
        p_signed_sum=p_signed, rej_signed_sum=int(p_signed <= 0.05),
        p_sum=float(res["p_sum"]), p_max=float(res["p_max"]),
        p_summax=float(res["p_summax"]), p_Q=float(res["p_Q"]),
        rej_sum=int(res["rej_sum"]), rej_max=int(res["rej_max"]),
        rej_summax=int(res["rej_summax"]), rej_Q=int(res["rej_Q"]),
        rej_alter=int(res["rej_alter"]), rej_whole=int(res["rej_whole"]),
        n_selected=int(len(res["rejected_feature"])),
        rejected_feature=[int(j) for j in res["rejected_feature"]],
        top_feature=int(order[0]),
        V_top=float(V[order[0]]),
        V_signal=[float(V[j]) for j in range(min(5, p))],
        seeds=s,
    )
    # Keep the permutation VIMP matrix so SIGNED_SUM and later rules need no refit.
    np.savez_compressed(dest.with_suffix(".npz"), scores=scores)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(row) + "\n")
    tmp.replace(dest)
    return dict(status="valid", stem=stem, seconds=row["seconds"], p=p, setting=setting, rep=rep)


def jobs_for(ps, cells, reps, n_perm, out):
    out_jobs = []
    for p in ps:
        for setting, strength in cells:
            for rep in reps:
                out_jobs.append((p, setting, strength, rep, n_perm, str(out)))
    return out_jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--p", type=int, nargs="+", default=list(P_GRID))
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--first-rep", type=int, default=1)
    ap.add_argument("--n-perm", type=int, default=999)
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--cells", nargs="*", default=None,
                    help="Optional subset, e.g. N0 A3:2 B4:3")
    a = ap.parse_args()
    cells = list(CELLS)
    if a.cells:
        cells = []
        for item in a.cells:
            if ":" in item:
                name, strength = item.split(":", 1)
                cells.append((name, float(strength)))
            else:
                cells.append((item, None))
        unknown = [c for c in cells if c not in CELLS]
        if unknown:
            raise SystemExit(f"cells outside the sensitivity grid: {unknown}")
    out = a.out.resolve()
    for folder in ("raw", "failed"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    reps = list(range(a.first_rep, a.first_rep + a.reps))
    jobs = jobs_for(a.p, cells, reps, a.n_perm, out)
    n_jobs = a.jobs if a.jobs > 0 else max(1, os.cpu_count() or 1)
    plan = dict(p=a.p, cells=[list(c) for c in cells], reps=reps, n_perm=a.n_perm,
                jobs=n_jobs, expected=len(jobs), master=MASTER, native=False)
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps(plan), flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        futs = [pool.submit(run_one, job) for job in jobs]
        for fut in as_completed(futs):
            rec = fut.result()
            done += 1
            print(json.dumps(dict(done=done, expected=len(jobs), **rec)), flush=True)
    failed = list((out / "failed").glob("*.json"))
    print(json.dumps(dict(status="done", valid=len(list((out / "raw").glob("*.json"))),
                          failed=len(failed), expected=len(jobs))), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

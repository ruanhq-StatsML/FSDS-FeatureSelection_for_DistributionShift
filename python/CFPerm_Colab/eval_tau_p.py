"""Observed-label tau fit only, for the p sensitivity.

Uses the same split, nuisances, DR pseudo-outcome, and tau forest as
cfperm_feature_pvals_with_alter. It skips label permutations and VIMP, because
those do not change the observed tau. Every p uses the sklearn forest.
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
from run_p_sensitivity import CELLS, MASTER, cell_id, seeds, truth_on_star


def fit_observed_tau(X, Y, W, streams):
    from CFPerm_vimp_combined import MODEL_REGISTRY

    X = np.ascontiguousarray(X, float)
    W = np.asarray(W, int).ravel()
    Y = np.asarray(Y, float).reshape(len(X))
    n, p = X.shape
    train, test = np.array_split(np.random.default_rng(streams["split"]).permutation(n), 2)
    star = np.random.default_rng(streams["star"]).normal(size=(1000, p))
    seed = streams["fit"]
    fit_m = MODEL_REGISTRY["rf_regressor"]["fit"]
    fit_tau = MODEL_REGISTRY["rf_regressor"]["fit"]
    ps = MODEL_REGISTRY["rf_classifier"]
    learner = ps["fit"](X[train], W[train], seed=seed + 2)
    raw = ps["predict"](learner, X)
    e = np.clip(raw, 0.01, 0.99)
    a, b = train[W[train] == 0], train[W[train] == 1]
    mu0 = fit_m(X[a], Y[a], seed=seed).predict(X)
    mu1 = fit_m(X[b], Y[b], seed=seed).predict(X)
    psi = mu1 - mu0 + (Y - np.where(W == 1, mu1, mu0)) * (W - e) / (e * (1 - e))
    tau_model = fit_tau(X[train], psi[train], seed=seed + 3)
    tau = tau_model.predict(star)
    return dict(tau=tau, star=star, psi_test=psi[test], e_test=raw[test], train=train, test=test)


def run_one(job):
    p, setting, strength, rep, out = job
    out = Path(out)
    stem = f"p{p}_{cell_id(setting, strength)}_r{rep:03d}"
    dest = out / "raw" / f"{stem}.json"
    if dest.exists():
        return dict(status="kept", stem=stem)
    from CFPerm_AB import DGP, configs

    s = seeds(p, setting, strength, rep)
    kw = configs(p)[setting](strength)
    df = DGP(p=p, seed=s["data"], **kw)
    X = df.iloc[:, :p].to_numpy()
    t0 = time.time()
    try:
        fit = fit_observed_tau(X, df.Y.to_numpy(), df["T"].to_numpy(), s)
    except Exception as exc:
        fail = out / "failed" / f"{stem}.json"
        fail.write_text(json.dumps(dict(stem=stem, error=repr(exc), trace=traceback.format_exc())) + "\n")
        return dict(status="failed", stem=stem, error=repr(exc))
    truth = truth_on_star(p, setting, strength, fit["star"])
    tau = np.asarray(fit["tau"], float)
    err = tau - truth
    row = dict(
        p=int(p), setting=setting, strength=strength, rep=int(rep),
        seconds=round(time.time() - t0, 3),
        Q=float(np.mean(tau ** 2)), level_sq=float(tau.mean() ** 2), H=float(tau.var()),
        MSE=float(np.mean(err ** 2)), truth_Q=float(np.mean(truth ** 2)),
        bias2=float(err.mean() ** 2), tau_mean=float(tau.mean()), truth_mean=float(truth.mean()),
        corr=float(np.corrcoef(tau, truth)[0, 1]) if np.std(truth) > 0 and np.std(tau) > 0 else None,
        psi_var=float(np.var(fit["psi_test"])), e_sd=float(np.std(fit["e_test"])),
        seeds=s,
    )
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(row) + "\n")
    tmp.replace(dest)
    return dict(status="valid", stem=stem, seconds=row["seconds"], MSE=row["MSE"], Q=row["Q"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--p", type=int, nargs="+", required=True)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--first-rep", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=0)
    a = ap.parse_args()
    out = a.out.resolve()
    for folder in ("raw", "failed"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    reps = list(range(a.first_rep, a.first_rep + a.reps))
    jobs = [(p, setting, strength, rep, str(out))
            for p in a.p for setting, strength in CELLS for rep in reps]
    n_jobs = a.jobs if a.jobs > 0 else max(1, os.cpu_count() or 1)
    plan = dict(p=a.p, reps=reps, jobs=n_jobs, expected=len(jobs), master=MASTER, native=False, tau_only=True)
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

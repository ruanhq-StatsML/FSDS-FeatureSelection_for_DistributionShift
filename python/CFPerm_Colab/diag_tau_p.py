"""RCA diagnostics for tau estimation as p grows.

Same seeds and observed-label fit as eval_tau_p.py. Records outcome-model R^2,
propensity spread, pseudo-outcome variance, and which features the tau forest
actually splits on. No label permutations.
"""
import os
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code"))
from run_p_sensitivity import CELLS, cell_id, seeds, truth_on_star


def support(p, setting):
    if setting in ("A3", "B1", "B4"):
        return np.array([0])
    if setting in ("A5", "B2", "B5"):
        return np.array([5])
    if setting == "A2":
        return np.arange(5)
    if setting in ("A4", "B3", "B6"):
        return np.arange(p)
    return np.array([], dtype=int)


def r2(y, yhat):
    y = np.asarray(y, float)
    yhat = np.asarray(yhat, float)
    sst = np.sum((y - y.mean()) ** 2)
    return float(1 - np.sum((y - yhat) ** 2) / sst) if sst > 0 else None


def run_one(job):
    p, setting, strength, rep, out = job
    out = Path(out)
    stem = f"p{p}_{cell_id(setting, strength)}_r{rep:03d}"
    dest = out / "raw" / f"{stem}.json"
    if dest.exists():
        return dict(status="kept", stem=stem)
    from CFPerm_AB import DGP, baseline, configs
    from CFPerm_vimp_combined import MODEL_REGISTRY

    s = seeds(p, setting, strength, rep)
    kw = configs(p)[setting](strength)
    df = DGP(p=p, seed=s["data"], **kw)
    X = np.ascontiguousarray(df.iloc[:, :p].to_numpy(), float)
    Y = df.Y.to_numpy(float)
    W = df["T"].to_numpy(int)
    n = len(X)
    train, test = np.array_split(np.random.default_rng(s["split"]).permutation(n), 2)
    star = np.random.default_rng(s["star"]).normal(size=(1000, p))
    seed = s["fit"]
    fit_m = MODEL_REGISTRY["rf_regressor"]["fit"]
    ps = MODEL_REGISTRY["rf_classifier"]
    t0 = time.time()
    learner = ps["fit"](X[train], W[train], seed=seed + 2)
    raw = ps["predict"](learner, X)
    e = np.clip(raw, 0.01, 0.99)
    a, b = train[W[train] == 0], train[W[train] == 1]
    mu0_model = fit_m(X[a], Y[a], seed=seed)
    mu1_model = fit_m(X[b], Y[b], seed=seed)
    mu0 = mu0_model.predict(X)
    mu1 = mu1_model.predict(X)
    psi = mu1 - mu0 + (Y - np.where(W == 1, mu1, mu0)) * (W - e) / (e * (1 - e))
    tau_model = fit_m(X[train], psi[train], seed=seed + 3)
    tau = tau_model.predict(star)
    truth = truth_on_star(p, setting, strength, star)
    beta0 = baseline(p)
    beta1 = np.asarray(kw.get("beta1", beta0), float)
    shift = float(kw.get("mean_shift", 0))
    mu_true = np.where(W[test] == 1, shift + X[test] @ beta1, X[test] @ beta0)
    mu_hat = np.where(W[test] == 1, mu1[test], mu0[test])
    used = set()
    split_total = 0
    split_support = 0
    supp = set(int(j) for j in support(p, setting))
    for est in tau_model.estimators_:
        feats = est.tree_.feature
        feats = feats[feats >= 0]
        used.update(int(j) for j in feats)
        split_total += int(len(feats))
        split_support += int(np.isin(feats, list(supp)).sum()) if supp else 0
    err = tau - truth
    row = dict(
        p=int(p), setting=setting, strength=strength, rep=int(rep),
        seconds=round(time.time() - t0, 3),
        MSE=float(np.mean(err ** 2)), Q=float(np.mean(tau ** 2)),
        truth_Q=float(np.mean(truth ** 2)),
        corr=float(np.corrcoef(tau, truth)[0, 1]) if np.std(truth) > 0 and np.std(tau) > 0 else None,
        mu_r2=r2(mu_true, mu_hat),
        e_sd=float(np.std(raw[test])),
        psi_var=float(np.var(psi[test])),
        psi_tau_corr=float(np.corrcoef(psi[test], truth_on_star(p, setting, strength, X[test]))[0, 1])
        if np.std(truth_on_star(p, setting, strength, X[test])) > 0 else None,
        n_used=int(len(used)), used_frac=float(len(used) / p),
        support_hit=float(len(supp & used) / len(supp)) if supp else None,
        support_split_share=float(split_support / split_total) if split_total and supp else None,
    )
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(row) + "\n")
    tmp.replace(dest)
    return dict(status="valid", stem=stem, seconds=row["seconds"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--p", type=int, nargs="+", required=True)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=0)
    a = ap.parse_args()
    out = a.out.resolve()
    (out / "raw").mkdir(parents=True, exist_ok=True)
    jobs = [(p, setting, strength, rep, str(out))
            for p in a.p for setting, strength in CELLS for rep in range(1, a.reps + 1)]
    n_jobs = a.jobs if a.jobs > 0 else max(1, os.cpu_count() or 1)
    print(json.dumps(dict(expected=len(jobs), jobs=n_jobs, p=a.p)), flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        futs = [pool.submit(run_one, job) for job in jobs]
        for fut in as_completed(futs):
            rec = fut.result()
            done += 1
            print(json.dumps(dict(done=done, expected=len(jobs), **rec)), flush=True)
    print(json.dumps(dict(status="done", valid=len(list((out / "raw").glob("*.json"))), expected=len(jobs))), flush=True)


if __name__ == "__main__":
    main()

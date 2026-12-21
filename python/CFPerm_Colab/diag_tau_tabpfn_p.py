"""p=500 tau diagnostic with TabPFN outcome models and the usual RF tau forest.

Same seeds, split, propensity forest, and tau forest as diag_tau_p.py.
Only the arm-specific outcome regressions change. No label permutations.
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
sys.path.insert(0, str(HERE))
from run_p_sensitivity import CELLS, cell_id, seeds, truth_on_star
from tabpfn_outcome import fit_tabpfn_outcome, predict_tabpfn_outcome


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
    p, setting, strength, rep, version, out = job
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
    train, test = np.array_split(np.random.default_rng(s["split"]).permutation(len(X)), 2)
    star = np.random.default_rng(s["star"]).normal(size=(1000, p))
    seed = s["fit"]
    fit_tau = MODEL_REGISTRY["rf_regressor"]["fit"]
    ps = MODEL_REGISTRY["rf_classifier"]
    t0 = time.time()
    learner = ps["fit"](X[train], W[train], seed=seed + 2)
    raw = ps["predict"](learner, X)
    e = np.clip(raw, 0.01, 0.99)
    a, b = train[W[train] == 0], train[W[train] == 1]
    t_mu = time.time()
    mu0_model = fit_tabpfn_outcome(X[a], Y[a], seed=seed, version=version)
    mu1_model = fit_tabpfn_outcome(X[b], Y[b], seed=seed, version=version)
    mu_seconds = time.time() - t_mu
    mu0 = predict_tabpfn_outcome(mu0_model, X)
    mu1 = predict_tabpfn_outcome(mu1_model, X)
    psi = mu1 - mu0 + (Y - np.where(W == 1, mu1, mu0)) * (W - e) / (e * (1 - e))
    tau_model = fit_tau(X[train], psi[train], seed=seed + 3)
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
        outcome_model="tabpfn", tau_model="rf_regressor", propensity_model="rf_classifier",
        tabpfn_version=getattr(mu0_model, "_cfperm_tabpfn_version", version),
        seconds=round(time.time() - t0, 3), mu_seconds=round(mu_seconds, 3),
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
    ap.add_argument("--p", type=int, default=500)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--first-rep", type=int, default=1)
    ap.add_argument("--version", default="auto", choices=("auto", "default", "v2"))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--cells", nargs="*", default=None)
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
    out = a.out.resolve()
    (out / "raw").mkdir(parents=True, exist_ok=True)
    reps = list(range(a.first_rep, a.first_rep + a.reps))
    jobs = [(a.p, setting, strength, rep, a.version, str(out))
            for setting, strength in cells for rep in reps]
    plan = dict(p=a.p, cells=[list(c) for c in cells], reps=reps, version=a.version,
                outcome_model="tabpfn", tau_model="rf_regressor", jobs=a.jobs, expected=len(jobs))
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps(plan), flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=max(1, a.jobs)) as pool:
        futs = [pool.submit(run_one, job) for job in jobs]
        for fut in as_completed(futs):
            rec = fut.result()
            done += 1
            print(json.dumps(dict(done=done, expected=len(jobs), **rec)), flush=True)
    print(json.dumps(dict(status="done", valid=len(list((out / "raw").glob("*.json"))), expected=len(jobs))), flush=True)


if __name__ == "__main__":
    main()

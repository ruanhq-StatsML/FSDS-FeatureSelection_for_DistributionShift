"""Full benchmark of the RF-based PO-risk FSDS (PermuCATE and LOCO on the PO-risk).

Scenarios
- synthetic: the four DGPs from ``synthetic_DGP.py`` (linear / nonlinear
  concept drift, linear / nonlinear covariate shift).
- tabular: the 8 OpenML datasets in ``real_data/tabular_datasets`` with
  linear, nonlinear (sin + quadratic) and nonlinear-interaction concept drift
  injected into the second batch.

Usage:  python run_porisk_rf_benchmark.py --reps 3 --out ../results/porisk_rf
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd

from fsds_porisk_rf import (
    RFConfig,
    porisk_loco_vimp,
    porisk_permucate_vimp,
    rf_domain_vimp,
    selection_metrics,
)
from synthetic_DGP import (
    SHIFTED_FEATURES,
    generate_concept_drift_dgp,
    generate_covariate_shift_dgp,
    generate_nonlinear_concept_drift_dgp,
    generate_nonlinear_covariate_shift_dgp,
    synthetic_injection_linear,
    synthetic_injection_nonlinear,
    synthetic_injection_nonlinear_interaction,
)

HERE = os.path.dirname(os.path.abspath(__file__))
TABULAR_DIR = os.path.join(HERE, "..", "real_data", "tabular_datasets")

# generate_concept_drift_dgp uses beta[:4] = arange(4) * delta_beta, so X_0 has no drift.
SYNTHETIC = {
    "linear_concept_drift": (lambda s: generate_concept_drift_dgp(delta_beta=0.5, rho=0.3, seed=s), [1, 2, 3]),
    "nonlinear_concept_drift": (lambda s: generate_nonlinear_concept_drift_dgp(delta_beta=0.5, rho=0.3, seed=s), SHIFTED_FEATURES),
    "linear_covariate_shift": (lambda s: generate_covariate_shift_dgp(gamma=0.5, rho=0.1, seed=s), SHIFTED_FEATURES),
    "nonlinear_covariate_shift": (lambda s: generate_nonlinear_covariate_shift_dgp(gamma=0.5, rho=0.3, seed=s), SHIFTED_FEATURES),
}

TABULAR_SHIFTS = {
    "linear": lambda a, b, c, d, s: synthetic_injection_linear(a, b, c, d, n_prop=0.3, seed=s),
    "nonlinear": lambda a, b, c, d, s: synthetic_injection_nonlinear(a, b, c, d, n_prop=0.3, seed=s),
    "nonlinear_interaction": lambda a, b, c, d, s: synthetic_injection_nonlinear_interaction(a, b, c, d, n_prop=0.3, seed=s),
}


def load_tabular(path, n_max, seed):
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    y = pd.to_numeric(df.pop("Y"), errors="coerce")
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype("category").cat.codes
    X = df.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median()).to_numpy(float)
    y = y.fillna(y.median()).to_numpy(float)
    keep = X.std(axis=0) > 0
    X = X[:, keep]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y), size=min(n_max, len(y)), replace=False)
    X, y = X[idx], y[idx]
    X = (X - X.mean(0)) / X.std(0)
    y = (y - y.mean()) / (y.std() + 1e-12)
    half = len(y) // 2
    return X[:half], y[:half], X[half:], y[half:]


def run_methods(X, Y, W, truth, seed, n_perm, cfg):
    p = X.shape[1]
    rows = []
    for name, fn in [
        ("porisk_permucate_rf", lambda: porisk_permucate_vimp(X, Y, W, n_perm=n_perm, seed=seed, cfg=cfg)),
        ("porisk_loco_rf", lambda: porisk_loco_vimp(X, Y, W, seed=seed, cfg=cfg)),
        ("rf_domain", lambda: {"vimp": rf_domain_vimp(X, W, seed=seed, cfg=cfg)}),
    ]:
        t0 = time.perf_counter()
        out = fn()
        m = selection_metrics(out["vimp"], truth, p)
        m.update(method=name, seconds=time.perf_counter() - t0, po_risk=out.get("po_risk", np.nan),
                 var_phi=out.get("var_phi", np.nan), po_r2=out.get("po_r2", np.nan),
                 top=",".join(map(str, np.argsort(-out["vimp"])[: len(truth)])))
        rows.append(m)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--n_perm", type=int, default=25)
    ap.add_argument("--n_tab", type=int, default=2000)
    ap.add_argument("--n_estimators", type=int, default=150)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "porisk_rf"))
    ap.add_argument("--only", choices=["synthetic", "tabular", "all"], default="all")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cfg = RFConfig(n_estimators=args.n_estimators)
    out_csv = os.path.join(args.out, f"metrics_{args.only}.csv")
    rows = []

    def flush():
        pd.DataFrame(rows).to_csv(out_csv, index=False)

    if args.only in ("synthetic", "all"):
        for si, (name, (gen, truth)) in enumerate(SYNTHETIC.items()):
            for rep in range(args.reps):
                seed = 10_000 + 100 * si + rep
                X, Y, W = gen(seed)
                for r in run_methods(X, Y, W, np.asarray(truth), seed, args.n_perm, cfg):
                    r.update(scenario="synthetic", dataset=name, shift=name, rep=rep, p=X.shape[1])
                    rows.append(r)
                    print(f"[syn] {name} rep{rep} {r['method']:22s} F1={r['F1']:.2f} AUC={r['selection_AUC']:.3f} {r['seconds']:.1f}s", flush=True)
                flush()

    if args.only in ("tabular", "all"):
        for di, path in enumerate(sorted(glob.glob(os.path.join(TABULAR_DIR, "df_*.csv")))):
            dname = os.path.basename(path)[3:-4]
            for shift, inject in TABULAR_SHIFTS.items():
                for rep in range(args.reps):
                    seed = 20_000 + 100 * di + 10 * list(TABULAR_SHIFTS).index(shift) + rep
                    a, b, c, d = load_tabular(path, args.n_tab, seed)
                    if a.shape[1] < 3:
                        continue
                    df1, df2, truth = inject(a, b, c, d, seed + 1)
                    X = np.vstack([df1[:, :-1], df2[:, :-1]])
                    Y = np.concatenate([df1[:, -1], df2[:, -1]])
                    W = np.concatenate([np.zeros(len(df1), int), np.ones(len(df2), int)])
                    for r in run_methods(X, Y, W, np.sort(np.asarray(truth, int)), seed, args.n_perm, cfg):
                        r.update(scenario="tabular", dataset=dname, shift=shift, rep=rep, p=X.shape[1])
                        rows.append(r)
                        print(f"[tab] {dname}/{shift} rep{rep} {r['method']:22s} F1={r['F1']:.2f} AUC={r['selection_AUC']:.3f} {r['seconds']:.1f}s", flush=True)
                    flush()

    df = pd.DataFrame(rows)
    summary = (
        df.groupby(["scenario", "shift", "method"])[["F1", "selection_AUC", "seconds"]]
        .mean()
        .round(3)
        .reset_index()
    )
    summary.to_csv(os.path.join(args.out, f"summary_{args.only}.csv"), index=False)
    print(summary.to_string(index=False))
    with open(os.path.join(args.out, f"config_{args.only}.json"), "w") as f:
        json.dump(vars(args), f, indent=2)


if __name__ == "__main__":
    main()

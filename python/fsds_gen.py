"""One entry point for generative-model feature diagnosis of distribution shift.

CLI
---
  # simulated covariate shift, flow-matching conditional sampler
  python3 fsds_gen.py --task covshift --method DC-CPI --sampler CFM --n 5000 --p 20

  # your data: csv with a 0/1 domain column T (and an outcome column Y for --task concept)
  python3 fsds_gen.py --task concept --method DistDrift --sampler NSF --data my.csv --out res.csv

Python
------
  from fsds_gen import diagnose
  df = diagnose(X, T, task="covshift", method="DC-CPI", sampler="CFM")
  df = diagnose(X, T, Y=Y, task="concept", method="DistDrift", sampler="NSF")

Returns one row per feature: score (larger = more shifted), pval (one-sided; None for methods
without a valid test), rank, reject (BH at level q).

--task covshift  methods: DC-CPI, DC-LOCO, MMD-LOCO, CondKL, CondW1, JointOT
--task concept   methods: CD-CPI, CD-LOCO, DistDrift
--sampler        Marginal, LinGauss, RFResid, QRF, NSF, CFM, CFM-reflow1, AmortCFM
                 (used by DC-CPI, CD-CPI, DistDrift)
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from gen_fsds import conceptdrift, covshift
from gen_fsds.metrics import bh_reject

COV_NAMES = {"DC-CPI": "DC-CPI:{s}", "DC-LOCO": "DC-LOCO", "MMD-LOCO": "MMD-LOCO",
             "CondKL": "CondKL:NSF", "CondW1": "CondW1:CFM", "JointOT": "JointOT:CFM"}
CD_NAMES = {"CD-CPI": "CD-CPI:{s}", "CD-LOCO": "CD-LOCO", "DistDrift": "DistDrift:{s}"}


def diagnose(X, T, Y=None, task="covshift", method=None, sampler="CFM", seed=0, q=0.1,
             feature_names=None) -> pd.DataFrame:
    X, T = np.asarray(X, float), np.asarray(T).astype(int)
    p = X.shape[1]
    names = list(feature_names) if feature_names is not None else [f"x{j}" for j in range(p)]
    if task == "covshift":
        method = method or "DC-CPI"
        full = COV_NAMES[method].format(s=sampler)
        ctx = covshift.Ctx(X[T == 0], X[T == 1], seed)
        r = covshift.get_method(full)(ctx)
    elif task == "concept":
        if Y is None:
            raise ValueError("--task concept needs an outcome Y")
        method = method or "DistDrift"
        full = CD_NAMES[method].format(s=sampler)
        Y = np.asarray(Y, float)
        ctx = conceptdrift.CDCtx(X[T == 0], Y[T == 0], X[T == 1], Y[T == 1], seed)
        r = conceptdrift.get_method(full)(ctx)
    else:
        raise ValueError(task)
    score, pval = np.asarray(r["score"], float), r["pval"]
    df = pd.DataFrame({"feature": names, "score": score})
    df["pval"] = np.asarray(pval, float) if pval is not None else np.nan
    df["rank"] = (-score).argsort().argsort() + 1
    df["reject"] = bh_reject(df["pval"].to_numpy(), q) if pval is not None else np.nan
    df.attrs["method"] = full
    return df


def _simulate(a):
    from gen_fsds.dgp import SEM, concept_drift_task, covariate_shift_task
    sem = SEM(p=a.p, seed=a.seed, noise_scale=a.noise_scale)
    if a.task == "covshift":
        X0, X1, truth = covariate_shift_task(sem, a.n, a.seed, a.kind or "mean", a.delta or 1.0)
        Y = None
    else:
        X0, Y0, X1, Y1, truth = concept_drift_task(sem, a.n, a.seed, a.kind or "mean", a.delta or 0.6)
        Y = np.r_[Y0, Y1]
    X = np.vstack([X0, X1])
    T = np.r_[np.zeros(len(X0)), np.ones(len(X1))]
    return X, T, Y, truth


def _load(path, ycol):
    d = pd.read_csv(path)
    T = d.pop("T").to_numpy()
    Y = d.pop(ycol).to_numpy() if ycol in d else None
    return d.to_numpy(float), T, Y, None, list(d.columns)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=["covshift", "concept"], default="covshift")
    ap.add_argument("--method", default=None)
    ap.add_argument("--sampler", default="CFM")
    ap.add_argument("--data", default=None, help="csv with column T (0/1) and, for concept, Y")
    ap.add_argument("--ycol", default="Y")
    ap.add_argument("--n", type=int, default=5000, help="simulation: rows per domain")
    ap.add_argument("--p", type=int, default=20)
    ap.add_argument("--kind", default=None, help="simulation: mean|scale|shape (covshift), mean|var (concept)")
    ap.add_argument("--delta", type=float, default=None)
    ap.add_argument("--noise-scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--q", type=float, default=0.1, help="BH level")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    names, truth = None, None
    if a.data:
        X, T, Y, _, names = _load(a.data, a.ycol)
    else:
        X, T, Y, truth = _simulate(a)
    df = diagnose(X, T, Y, a.task, a.method, a.sampler, a.seed, a.q, names)
    if truth is not None:
        df["truth"] = ["strict" if j in truth["strict"] else "cond" if j in truth["cond"]
                       else "desc" if j in truth["desc"] else "" for j in range(len(df))]
    print(f"# {df.attrs['method']}")
    print(df.sort_values("rank").to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    if a.out:
        df.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()

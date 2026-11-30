"""Where do DistDrift false positives come from?  Oracle vs learned pseudo-outcome.

Same downstream CPI in both arms: regress the pseudo-outcome L on x (RF), resample X_j with a QRF
conditional sampler, paired one-sided t-test.  The ONLY difference is how L is produced:

  oracle   L from the true densities q1(y|x), q0(y|x) of the simulator
  learned  L from a zuko NSF q(y | x, T) fitted on split A (what DistDrift does)

If the oracle arm is calibrated and the learned arm is not, the detection logic is sound and the
excess false positives are density-estimation error leaking into D(x).  Nulls are split into
features that enter the base mean function f(x) ("base") and the rest.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from ..conceptdrift import CDCtx, _rf
from ..dgp import SEM, ConceptFunction, concept_drift_task
from ..flows import NSF1D
from ..metrics import evaluate, paired_one_sided_p
from ..samplers import make_sampler

SIGMA = 0.5


def oracle_L(cf, X, Y, kind, delta):
    r = Y - cf.f(X)
    h = cf.h(X)
    if kind == "mean":
        return (r ** 2 - (r - delta * h) ** 2) / (2 * SIGMA ** 2)
    return -delta * h - r ** 2 / (2 * SIGMA ** 2 * np.exp(2 * delta * h)) + r ** 2 / (2 * SIGMA ** 2)


def cpi_on_pseudo(ctx, XB, LB, XC, LC, sampler, seed, B=5):
    lo, hi = np.percentile(LB, [1, 99])
    LB, LC = np.clip(LB, lo, hi), np.clip(LC, lo, hi)
    D = _rf(seed + 5, leaf=20).fit(XB, LB)
    rng = np.random.default_rng(seed + 37)
    base = (LC - D.predict(XC)) ** 2
    ds = []
    for j in range(ctx.p):
        draws = sampler.sample(XC, j, B, rng)
        loss = np.zeros(len(XC))
        for b in range(B):
            Xt = XC.copy()
            Xt[:, j] = draws[b]
            loss += (LC - D.predict(Xt)) ** 2
        ds.append(loss / B - base)
    st = [paired_one_sided_p(d) for d in ds]
    return np.array([np.mean(d) for d in ds]), np.array([s[1] for s in st])


def run(seed, kind, delta, n=5000, p=20):
    import torch
    torch.set_num_threads(1)
    sem = SEM(p=p, seed=seed)
    X0, Y0, X1, Y1, truth = concept_drift_task(sem, n, seed, kind, delta, sigma=SIGMA)
    S = tuple(truth["strict"])
    cf = ConceptFunction(p, S, seed + 7)
    ctx = CDCtx(X0, Y0, X1, Y1, seed)
    rows_in = lambda idx: idx[ctx.T[idx] == 1]
    iB, iC = rows_in(ctx.iB), rows_in(ctx.iC)
    XB, XC = ctx.X[iB], ctx.X[iC]
    sampler = make_sampler("QRF", p, seed=seed).fit(ctx.XA_B)
    A = ctx.iA
    q = NSF1D(p + 1, seed=seed).fit(ctx.Y[A], np.column_stack([ctx.X[A], ctx.T[A]]))

    def learned(idx):
        X, Y = ctx.X[idx], ctx.Y[idx]
        return (q.log_prob(Y, np.column_stack([X, np.ones(len(X))]))
                - q.log_prob(Y, np.column_stack([X, np.zeros(len(X))])))

    base_feats = set(cf.base.tolist()) | set(cf.pair.tolist())
    out = []
    for arm, LB, LC in [("oracle", oracle_L(cf, XB, ctx.Y[iB], kind, delta), oracle_L(cf, XC, ctx.Y[iC], kind, delta)),
                        ("learned", learned(iB), learned(iC))]:
        score, pv = cpi_on_pseudo(ctx, XB, LB, XC, LC, sampler, seed)
        m = evaluate(score, pv, truth, p)
        null = np.array([j not in S for j in range(p)])
        isbase = np.array([j in base_feats for j in range(p)])
        out.append(dict(seed=seed, kind=kind, delta=delta, arm=arm, **m,
                        fpr_base=float((pv[null & isbase] <= .05).mean()) if (null & isbase).any() else np.nan,
                        fpr_other=float((pv[null & ~isbase] <= .05).mean()) if (null & ~isbase).any() else np.nan,
                        L_corr=float(np.corrcoef(oracle_L(cf, XC, ctx.Y[iC], kind, delta), learned(iC))[0, 1])))
    return out


def main():
    from joblib import Parallel, delayed
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_gen/distdrift_diag")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    def one(s, kind, delta):
        path = os.path.join(a.out, f"{kind}_s{s}.json")
        if not os.path.exists(path):
            json.dump(run(s, kind, delta), open(path, "w"))
        return path

    jobs = [(s, k, d) for s in a.seeds for k, d in [("var", 1.0), ("mean", 0.6)]]
    for p in Parallel(n_jobs=a.jobs, return_as="generator_unordered")(delayed(one)(*j) for j in jobs):
        print(p, flush=True)


def summarize(root):
    import glob

    import pandas as pd
    rows = [r for f in sorted(glob.glob(os.path.join(root, "*.json"))) for r in json.load(open(f))]
    d = pd.DataFrame(rows)
    cols = ["auc_strict", "prec_at_k", "fpr", "fpr_base", "fpr_other", "power", "L_corr"]
    return d.groupby(["kind", "arm"])[cols].mean().round(3)


if __name__ == "__main__":
    main()

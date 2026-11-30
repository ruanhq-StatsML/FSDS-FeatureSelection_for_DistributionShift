"""Simulation benchmark: coverage, CI width and OOD-audit share for OOD-guided active evaluation.

Methods (all use exactly `budget` audits)
  SRS         simple random sample, t interval with finite-population correction
  PPI-SRS     one stratum: proxy fitted on the first 50 audits, SRS correction on the rest
  Strat-prop  OOD strata, proportional allocation, proxy + stratified correction
  Neyman      same, variance-greedy allocation (lambda = 0)
  OOD l=...   same, with the OOD regulariser

    python3 -m ood_eval.benchmark --reps 300 --jobs 2 --out results_ood
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import t as student_t

from .active_eval import allocate, finish, pilot_stage

SCENARIOS = ["cont_het", "cont_null", "bin_ood", "bin_weak"]
LAMBDAS = [0.05, 0.1, 0.5, 1.0]


def make_pool(kind, N, seed, d=8):
    r = np.random.default_rng(10_000 + seed)
    X = r.normal(size=(N, d))
    if kind in ("cont_het", "bin_ood"):
        s = np.sqrt((X[:, :3] ** 2).sum(1)) + 0.5 * r.normal(size=N)
    else:
        s = r.normal(size=N)
    zs = (s - s.mean()) / s.std()
    rank = np.argsort(np.argsort(s)) / N
    if kind == "cont_het":
        y = 0.8 * X[:, 0] + 0.5 * X[:, 1] + 0.3 * X[:, 0] * X[:, 1] + (0.3 + 1.2 * rank ** 2) * r.normal(size=N)
    elif kind == "cont_null":
        y = 0.8 * X[:, 0] + 0.5 * X[:, 1] + 0.3 * X[:, 0] * X[:, 1] + 0.7 * r.normal(size=N)
    elif kind == "bin_ood":
        y = (r.random(N) < 1 / (1 + np.exp(-(1.5 - 1.2 * zs + 0.8 * X[:, 0])))).astype(float)
    else:
        y = (r.random(N) < 1 / (1 + np.exp(-(0.5 + 0.3 * X[:, 0])))).astype(float)
    return X, s, y, rank


def srs(y, budget, rng, alpha=0.05):
    N = len(y)
    idx = rng.choice(N, budget, replace=False)
    v = y[idx]
    se = np.sqrt((1 - budget / N) * v.var(ddof=1) / budget)
    q = student_t.ppf(1 - alpha / 2, budget - 1)
    return v.mean(), se, idx, q


def one_rep(kind, seed, budgets, N=5000, K=10, pilot=5):
    X, s, y, rank = make_pool(kind, N, seed)
    truth = y.mean()
    audit = lambda i: y[i]
    bounded = (0.0, 1.0) if kind.startswith("bin") else None
    plans = {"K": pilot_stage(X, s, audit, K=K, pilot=pilot, seed=seed),
             "1": pilot_stage(X, s, audit, K=1, pilot=50, seed=seed)}
    rng = np.random.default_rng(seed + 1)
    rows = []

    def rec(method, budget, est, lo, hi, idx, proxy=""):
        rows.append(dict(kind=kind, seed=seed, budget=budget, method=method, est=est, err=est - truth,
                         width=hi - lo, cover=float(lo <= truth <= hi),
                         top=float((rank[idx] >= 0.8).mean()), proxy=proxy))

    for B in budgets:
        m, se, idx, q = srs(y, B, rng)
        lo, hi = m - q * se, m + q * se
        if bounded:
            lo, hi = max(lo, 0), min(hi, 1)
        rec("SRS", B, m, lo, hi, idx)
        r = finish(plans["1"], audit, allocate(plans["1"], B, 0.0, "prop"), bounded=bounded)
        rec("PPI-SRS", B, r["estimate"], *r["ci"], r["audited_indices"], r["proxy_model"])
        cfg = [("Strat-prop", 0.0, "prop"), ("Neyman", 0.0, "acq")] + [(f"OOD l={l}", l, "acq") for l in LAMBDAS]
        for name, lam, mode in cfg:
            r = finish(plans["K"], audit, allocate(plans["K"], B, lam, mode), bounded=bounded)
            rec(name, B, r["estimate"], *r["ci"], r["audited_indices"], r["proxy_model"])
    return rows


def summarize(df):
    g = df.groupby(["kind", "budget", "method"], sort=False)
    out = g.agg(coverage=("cover", "mean"), width=("width", "mean"), rmse=("err", lambda e: np.sqrt((e ** 2).mean())),
                top20=("top", "mean"), reps=("seed", "nunique")).reset_index()
    base = out[out.method == "SRS"].set_index(["kind", "budget"])["width"]
    out["width_vs_SRS"] = out.apply(lambda r: r.width / base[(r.kind, r.budget)], axis=1)
    return out.round(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--budgets", type=int, nargs="+", default=[100, 300])
    ap.add_argument("--N", type=int, default=5000)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", default="results_ood")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(k, s) for k in SCENARIOS for s in range(a.reps)]
    res = Parallel(n_jobs=a.jobs, verbose=5)(delayed(one_rep)(k, s, a.budgets, a.N) for k, s in jobs)
    df = pd.DataFrame([r for rs in res for r in rs])
    df.to_csv(os.path.join(a.out, "runs.csv"), index=False)
    summ = summarize(df)
    summ.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    pr = df[df.method == "Neyman"].groupby("kind")["proxy"].value_counts(normalize=True).unstack(fill_value=0)
    pr.round(2).to_csv(os.path.join(a.out, "proxy_choice.csv"))
    pd.set_option("display.width", 200)
    print(summ.to_string(index=False))
    print(pr.round(2))


if __name__ == "__main__":
    main()

"""Calibration of conditional-randomization (CRT) p-values vs the CPI t-test.

For the covariate-shift task we test H0_j: T ⟂ X_j | X_-j for every feature with

* a *fixed* statistic computed on the held-out split, and
* resamples X~_j ~ sampler(. | X_-j)  (CRT: p = (1 + #{S(x~) >= S(x)}) / (B + 1)).

Statistics:  'Brier' = -Brier risk of a gradient-boosting domain classifier;
             'KL'    = mean conditional log-likelihood ratio from zuko flows q(x_j | x_-j, T).
The CRT is valid for ANY statistic (validity comes from the resampling, not from the statistic),
so the miscalibrated CondKL estimator can be reused as a CRT statistic.

    python -m gen_fsds.experiments.crt_calibration --out results_gen/crt --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from ..covshift import Ctx
from ..dgp import SEM, covariate_shift_task
from ..flows import NSF1D
from ..metrics import bh_reject, paired_one_sided_p
from ..samplers import make_sampler

B_CRT = 199


def run_seed(seed: int, n: int = 5000, p: int = 20, kind: str = "mean", delta: float = 1.0,
             noise_scale: float = 1.0):
    import torch
    torch.set_num_threads(1)
    sem = SEM(p=p, seed=seed, noise_scale=noise_scale)
    X0, X1, truth = covariate_shift_task(sem, n, seed, kind, delta)
    ctx = Ctx(X0, X1, seed)
    Xtr, Xte, Ttr, Tte = ctx.Xtr, ctx.Xte, ctx.Ttr, ctx.Tte
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed).fit(Xtr, Ttr)

    def brier_rows(X):
        return (clf.predict_proba(X)[:, 1] - Tte) ** 2

    base_rows = brier_rows(Xte)
    kl_models = {}

    def kl_model(j):
        if j not in kl_models:
            c = np.column_stack([np.delete(Xtr, j, 1), Ttr])
            kl_models[j] = NSF1D(p, seed=seed + j).fit(Xtr[:, j], c)
        return kl_models[j]

    def kl_stat(j, xj):
        f = kl_model(j)
        Xm = np.delete(Xte, j, 1)
        return float(np.mean(f.log_prob(xj, np.column_stack([Xm, Tte])) - f.log_prob(xj, np.column_stack([Xm, 1 - Tte]))))

    cond = set(truth["cond"])
    desc = set(truth["desc"])
    specs = [("Marginal", None), ("QRF", None), ("CFM", 1), ("CFM", 20), ("CFM-reflow1", 1)]
    kl_specs = {("Marginal", None), ("QRF", None), ("CFM-reflow1", 1)}
    rows = []
    for name, K in specs:
        s = make_sampler(name, p, seed=seed).fit(Xtr)
        rng = np.random.default_rng(seed + 99)
        label = name if K is None else f"{name}@{K}"
        for j in range(p):
            t0 = time.time()
            kw = {} if K is None else {"n_steps": K}
            draws = s.sample(Xte, j, B_CRT, rng, **kw)
            Xt = Xte.copy()
            s0 = -base_rows.mean()
            sb = np.empty(B_CRT)
            loss5 = np.zeros(len(Xte))
            for b in range(B_CRT):
                Xt[:, j] = draws[b]
                r = brier_rows(Xt)
                sb[b] = -r.mean()
                if b < 5:
                    loss5 += r / 5
            rec = dict(seed=seed, sampler=label, j=j, cond=j in cond, desc=j in desc,
                       p_crt_brier=float((1 + (sb >= s0).sum()) / (B_CRT + 1)),
                       p_t_brier=paired_one_sided_p(loss5 - base_rows)[1])
            if (name, K) in kl_specs:
                k0 = kl_stat(j, Xte[:, j])
                kb = np.array([kl_stat(j, draws[b]) for b in range(B_CRT)])
                rec["p_crt_kl"] = float((1 + (kb >= k0).sum()) / (B_CRT + 1))
                rec["kl_stat"] = k0
            rec["sec"] = time.time() - t0
            rows.append(rec)
    return rows


def main():
    from joblib import Parallel, delayed
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_gen/crt")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--noise-scale", type=float, default=1.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    def one(s):
        path = os.path.join(a.out, f"s{s}.json")
        if not os.path.exists(path):
            json.dump(run_seed(s, noise_scale=a.noise_scale), open(path, "w"))
        return s

    for s in Parallel(n_jobs=a.jobs, return_as="generator_unordered")(delayed(one)(s) for s in a.seeds):
        print("seed", s, "done", flush=True)


def summarize(root: str):
    import glob

    import pandas as pd
    from scipy import stats
    rows = [r for f in sorted(glob.glob(os.path.join(root, "s*.json"))) for r in json.load(open(f))]
    d = pd.DataFrame(rows)
    out = []
    for (sam), g in d.groupby("sampler", sort=False):
        for col in ["p_t_brier", "p_crt_brier", "p_crt_kl"]:
            if col not in g or g[col].isna().all():
                continue
            nul, alt = g[~g.cond][col], g[g.cond][col]
            desc = g[g.desc][col]
            fdp, pw = [], []
            for sd, gs in g.groupby("seed"):
                rej = bh_reject(gs.sort_values("j")[col].values, 0.1)
                c = gs.sort_values("j").cond.values
                fdp.append((~c[rej]).mean() if rej.any() else 0.0)
                pw.append(rej[c].mean())
            out.append(dict(sampler=sam, test=col, n_null=len(nul),
                            fpr05=round((nul <= .05).mean(), 3), fpr10=round((nul <= .10).mean(), 3),
                            fpr_desc05=round((desc <= .05).mean(), 3) if len(desc) else np.nan,
                            ks_null=round(stats.kstest(nul, "uniform").statistic, 3),
                            power05=round((alt <= .05).mean(), 3),
                            bh_fdp=round(float(np.mean(fdp)), 3), bh_power=round(float(np.mean(pw)), 3)))
    return pd.DataFrame(out)


if __name__ == "__main__":
    main()

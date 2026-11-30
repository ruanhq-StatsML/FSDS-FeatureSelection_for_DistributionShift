"""OOD-regularized human auditing for judge / model evaluation (one file).

Pipeline
  1. history (audited): features X_h, judge score f_h, human label y_h
  2. pool (unlabelled): X, f
  3. plan   -> calibrated proxy g, residual sd v(X), OOD rank, inclusion probabilities pi
  4. audit  -> humans label the items with xi_i = 1 (Poisson sampling, E[sum xi] = budget)
  5. estimate -> IPW-PPI: mean(g) + (1/N) sum xi_i (y_i - g_i) / pi_i, Wald CI, overall and top-OOD subgroup

pi_i = budget * [ alpha / N + (1 - alpha) * w_i / sum(w) ],  w_i = v(X_i) * (1 + lam * OOD_rank_i)
The estimator is design-unbiased for any proxy because pi is known; OOD only moves audits to shifted items.

CLI
  python ood_audit.py plan --history h.csv --pool p.csv --features a b c --judge f --label y --budget 200 --out plan.csv
  python ood_audit.py estimate --plan plan.csv --labels audited.csv --label y      # audited.csv: id, y
  python ood_audit.py selftest
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict


def ood_rank(X_ref, X_new, seed=0):
    """Cross-fitted P(pool | x) from a balanced domain classifier, returned as a rank in [0, 1)."""
    X = np.vstack([X_ref, X_new])
    d = np.r_[np.zeros(len(X_ref), int), np.ones(len(X_new), int)]
    p = np.empty(len(X))
    for tr, te in StratifiedKFold(3, shuffle=True, random_state=seed).split(X, d):
        m = RandomForestClassifier(100, max_depth=6, min_samples_leaf=10, class_weight="balanced",
                                   n_jobs=1, random_state=seed).fit(X[tr], d[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    s = p[len(X_ref):]
    return np.argsort(np.argsort(s)) / len(s), s


def inclusion_probs(v, ood_rk, budget, lam=1.0, alpha=0.5, floor=0.3):
    """Poisson inclusion probabilities, sum = budget, p_i >= floor * budget / N, p_i <= 1."""
    N = len(v)
    w = np.asarray(v, float) * (1 + lam * np.asarray(ood_rk, float))
    p = budget * (alpha / N + (1 - alpha) * w / w.sum())
    for _ in range(50):
        p = np.clip(p * budget / p.sum(), floor * budget / N, 1.0)
    return p


def plan(X_h, f_h, y_h, X, f, budget, lam=1.0, alpha=0.5, seed=0):
    """Fit proxy + residual-sd model on history and return a per-item audit plan (DataFrame)."""
    Zh, Z = np.c_[X_h, f_h], np.c_[X, f]
    gbm = lambda: HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, random_state=seed)
    g_h = cross_val_predict(gbm(), Zh, y_h, cv=KFold(5, shuffle=True, random_state=seed))
    proxy = np.clip(gbm().fit(Zh, y_h).predict(Z), np.min(y_h), np.max(y_h))
    rf = RandomForestRegressor(200, min_samples_leaf=10, random_state=seed, n_jobs=1).fit(Zh, (y_h - g_h) ** 2)
    vh = np.clip(rf.predict(Z), 0, None)
    v = np.sqrt(vh + 0.1 * vh.mean() + 1e-12)
    rk, raw = ood_rank(X_h, X, seed)
    pi = inclusion_probs(v, rk, budget, lam, alpha)
    return pd.DataFrame(dict(proxy=proxy, sd_hat=v, ood_raw=raw, ood_rank=rk, pi=pi))


def draw(plan_df, seed=0):
    """Poisson audit draw; returns a boolean mask of the items to send to humans."""
    return np.random.default_rng(seed).random(len(plan_df)) < plan_df.pi.to_numpy()


def estimate(plan_df, audited, y, top=0.2, level=0.95, ci="t"):
    """IPW-PPI estimate and CI for the whole pool and the top-`top` OOD subgroup.

    audited: boolean mask (len N), y: labels aligned with the pool (values only used where audited).
    ci="t": Student-t with df = n_audited - 1 (recommended: the Wald-z interval under-covers when a
    subgroup has fewer than ~10 audits); ci="z": Wald. `low_n` flags subgroups with fewer than 10 audits.
    """
    f, pi = plan_df.proxy.to_numpy(), plan_df.pi.to_numpy()
    xi = np.asarray(audited, bool)
    r = np.where(xi, np.nan_to_num(np.asarray(y, float)) - f, 0.0)
    out = {}
    for name, ix in {"all": np.arange(len(f)), f"top{int(top * 100)}_ood": np.where(plan_df.ood_rank >= 1 - top)[0]}.items():
        est = f[ix].mean() + np.sum(r[ix] / pi[ix]) / len(ix)
        se = np.sqrt(np.sum(xi[ix] * (1 - pi[ix]) / pi[ix] ** 2 * r[ix] ** 2)) / len(ix)
        na = int(xi[ix].sum())
        z = norm.ppf(0.5 + level / 2) if ci == "z" else student_t.ppf(0.5 + level / 2, max(na - 1, 1))
        out[name] = dict(estimate=est, se=se, lo=est - z * se, hi=est + z * se, n_pool=len(ix), n_audited=na,
                         n_expected=float(pi[ix].sum()), low_n=na < 10)
    return out


def selftest(reps=300, N=1500, H=600, budget=150, ci="t"):
    """Synthetic covariate shift (the judge is noisier on shifted items, unseen in history): check coverage (overall / top-OOD) and the audit share of shifted items."""
    rng = np.random.default_rng(0)
    gen = lambda n, mu: rng.normal(mu, 1, (n, 4))
    def label(X):
        p = 1 / (1 + np.exp(-(X[:, 0] + 0.5 * X[:, 1] ** 2 - 0.5)))
        return (rng.random(len(X)) < p).astype(float)
    Xh, X = gen(H, 0.0), gen(N, 0.0)
    sh = rng.random(N) < 0.3
    X[:, 3] += np.where(sh, 2.0, 0)
    yh, y = label(Xh), label(X)
    fh = np.clip(1 / (1 + np.exp(-Xh[:, 0])) + rng.normal(0, 0.2, H), 0, 1)
    f = np.clip(1 / (1 + np.exp(-X[:, 0])) + rng.normal(0, 0.2 + 0.5 * sh, N), 0, 1)
    P = plan(Xh, fh, yh, X, f, budget)
    truth = {"all": y.mean(), "top20_ood": y[P.ood_rank >= 0.8].mean()}
    hit = {k: [] for k in truth}; share = []
    for s in range(reps):
        a = draw(P, s)
        e = estimate(P, a, y, ci=ci)
        for k in truth:
            hit[k].append(e[k]["lo"] <= truth[k] <= e[k]["hi"])
        share.append(a[P.ood_rank >= 0.8].mean() / a.mean())
    print(f"coverage all={np.mean(hit['all']):.3f} top20_ood={np.mean(hit['top20_ood']):.3f} "
          f"(nominal 0.95, MC se ~{np.sqrt(.05 * .95 / reps):.3f}); audit rate in top-20% OOD = {np.mean(share):.2f} x average")


def _cli():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--history"); p.add_argument("--pool"); p.add_argument("--features", nargs="+")
    p.add_argument("--judge", default="f"); p.add_argument("--label", default="y"); p.add_argument("--id", default=None)
    p.add_argument("--budget", type=int, default=200); p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--alpha", type=float, default=0.5); p.add_argument("--seed", type=int, default=0); p.add_argument("--out", default="plan.csv")
    e = sub.add_parser("estimate")
    e.add_argument("--plan"); e.add_argument("--labels"); e.add_argument("--label", default="y"); e.add_argument("--id", default="id")
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    if a.cmd == "plan":
        h, pool = pd.read_csv(a.history), pd.read_csv(a.pool)
        P = plan(h[a.features].to_numpy(float), h[a.judge].to_numpy(float), h[a.label].to_numpy(float),
                 pool[a.features].to_numpy(float), pool[a.judge].to_numpy(float), a.budget, a.lam, a.alpha, a.seed)
        P.insert(0, "id", pool[a.id] if a.id else np.arange(len(pool)))
        P["audit"] = draw(P, a.seed)
        P.to_csv(a.out, index=False)
        print(f"{int(P.audit.sum())} items to audit ({a.out}); top-20% OOD audit rate x{P.audit[P.ood_rank >= .8].mean() / P.audit.mean():.2f}")
        return
    P = pd.read_csv(a.plan); L = pd.read_csv(a.labels)
    y = P[["id"]].merge(L, on="id", how="left")[a.label].to_numpy(float)
    audited = P.audit.to_numpy(bool) & ~np.isnan(y)
    for k, v in estimate(P, audited, y).items():
        print(k, {kk: round(float(vv), 4) if isinstance(vv, (float, np.floating)) else vv for kk, vv in v.items()})


if __name__ == "__main__":
    _cli()

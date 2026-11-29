"""OOD-guided active evaluation: stratified PPI / difference estimator with variance-greedy allocation.

One pass:  pilot (stratified by OOD score)  ->  proxy selection  ->  greedy allocation  ->  audit  ->  CI.

    res = active_evaluation(X, ood_score, audit, budget=200, ood_lambda=0.1)

Estimand: mean of the audited metric over the N-item pool (finite population).
Validity: every pool item is sampled with a known, design-controlled probability (uniform inside
each stratum, stratum sizes fixed after the pilot), so the estimator is design-unbiased for any
proxy and any ood_lambda.  Proxy quality and lambda only change the variance.

Acquisition:  k* = argmin_k [ -g_k - lambda * ood_k ],   g_k = drop_k / max_j drop_j in [0, 1],
drop_k = W_k^2 sigma_k^2 / (n_k (n_k + 1))  (variance reduction of one more audit in stratum k),
ood_k in [0, 1] the min-max normalised stratum OOD score.  lambda is therefore "how many percent of
the best variance gain I give up for an extra unit of OOD priority".
lambda = 0 is Neyman allocation; larger lambda trades variance for audits on high-OOD strata.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import t as student_t
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def default_proxies(seed=0, rf_trees=100):
    return {
        "constant": DummyRegressor(),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "rf": RandomForestRegressor(rf_trees, min_samples_leaf=5, random_state=seed, n_jobs=1),
    }


@dataclass
class Plan:
    N: int
    groups: list
    pools: list
    idx_p: np.ndarray
    y_p: np.ndarray
    proxy: np.ndarray
    proxy_name: str
    proxy_scores: dict
    sigma2: np.ndarray
    resid_var: float
    ood: np.ndarray
    M: np.ndarray
    Xf: np.ndarray = None
    cv_resid: np.ndarray = None

    @property
    def W(self):
        return self.M / self.N


def pilot_stage(X, ood_score, audit, K=10, pilot=5, seed=0, proxies=None, margin=0.05, nu_prior=3.0,
                append_ood=True):
    """Stratify by OOD score, audit `pilot` random items per stratum, select and fit the proxy."""
    rng = np.random.default_rng(seed)
    s = np.asarray(ood_score, float).ravel()
    N = len(s)
    X = np.asarray(X, float).reshape(N, -1)
    Xf = np.column_stack([X, s]) if append_ood else X

    groups = [rng.permutation(g) for g in np.array_split(np.argsort(s, kind="stable"), K)]
    if min(len(g) for g in groups) <= pilot + 1:
        raise ValueError("strata too small for this pilot size")
    pilot_groups = [g[:pilot] for g in groups]
    pools = [g[pilot:] for g in groups]
    idx_p = np.concatenate(pilot_groups)
    y_p = np.array([audit(int(i)) for i in idx_p], float)

    models = proxies or default_proxies(seed)
    cv = KFold(min(5, len(idx_p)), shuffle=True, random_state=seed)
    cvpred = {k: cross_val_predict(m, Xf[idx_p], y_p, cv=cv) for k, m in models.items()}
    scores = {k: float(np.var(y_p - p)) for k, p in cvpred.items()}
    best = min(scores, key=scores.get)
    if "constant" in scores and best != "constant" and scores[best] > (1 - margin) * scores["constant"]:
        best = "constant"
    proxy = models[best].fit(Xf[idx_p], y_p).predict(Xf)

    resid = y_p - cvpred[best]
    pooled = max(float(np.var(resid)), 1e-8)
    cuts = np.r_[0, np.cumsum([len(g) for g in pilot_groups])]
    sigma2 = np.array([
        (np.var(resid[a:b]) * (b - a) + nu_prior * pooled) / (b - a + nu_prior)
        for a, b in zip(cuts[:-1], cuts[1:])
    ])
    ood = np.array([s[g].mean() for g in groups])
    ood = (ood - ood.min()) / max(np.ptp(ood), 1e-12)
    return Plan(N, groups, pools, idx_p, y_p, proxy, best, scores, sigma2, pooled, ood,
                np.array([len(p) for p in pools]), Xf, resid)


def allocate(plan: Plan, budget: int, ood_lambda: float = 0.0, mode: str = "acq", min_per_stratum: int = 2):
    """Pool allocation n_k with sum n_k = budget - #pilot.  mode: 'acq' (variance + OOD) or 'prop'."""
    M, W, s2 = plan.M, plan.W, plan.sigma2
    n_left = budget - len(plan.idx_p)
    counts = np.minimum(M, min_per_stratum).astype(int)
    if budget > plan.N or n_left < counts.sum():
        raise ValueError("Invalid audit budget")
    for _ in range(n_left - counts.sum()):
        el = np.where(counts < M)[0]
        if len(el) == 0:
            break
        n = counts[el]
        if mode == "prop":
            k = el[np.argmin(n / M[el])]
        else:
            drop = W[el] ** 2 * s2[el] / (n * (n + 1))
            gain = drop / max(drop.max(), 1e-18)
            k = el[np.argmin(-gain - ood_lambda * plan.ood[el])]
        counts[k] += 1
    return counts


def finish(plan: Plan, audit, counts, alpha=0.05, nu=2.0, var_floor=0.05, bounded=None):
    """Audit the allocated items and return the stratified difference-estimator CI."""
    N, W, M = plan.N, plan.W, plan.M
    est = plan.proxy.mean() + np.sum(plan.y_p - plan.proxy[plan.idx_p]) / N
    audited, stats = list(plan.idx_p), []
    for k, pool in enumerate(plan.pools):
        if M[k] == 0 or counts[k] == 0:
            continue
        idx = pool[:counts[k]]
        r = np.array([audit(int(i)) for i in idx], float) - plan.proxy[idx]
        est += W[k] * r.mean()
        stats.append((k, len(idx), r.var(ddof=1) if len(idx) > 1 else np.nan))
        audited.extend(idx)

    dof = np.array([n - 1 for _, n, v in stats if n > 1], float)
    vs = np.array([v for _, n, v in stats if n > 1], float)
    s2_pool = float((dof * vs).sum() / dof.sum()) if len(dof) else plan.resid_var
    s2_pool = max(s2_pool, var_floor * plan.resid_var, 1e-12)

    var, parts = 0.0, []
    for k, n, v in stats:
        if n >= M[k]:
            continue
        v = s2_pool if np.isnan(v) else v
        shrunk = ((n - 1) * v + nu * s2_pool) / (n - 1 + nu)
        vk = W[k] ** 2 * (1 - n / M[k]) * shrunk / n
        var += vk
        parts.append((vk, n - 1 + nu))
    se = float(np.sqrt(var))
    df = var ** 2 / sum(v ** 2 / d for v, d in parts) if parts and var > 0 else np.inf
    q = student_t.ppf(1 - alpha / 2, max(df, 1.0)) if np.isfinite(df) else 1.96
    ci = (est - q * se, est + q * se)
    if bounded is not None:
        ci = (max(ci[0], bounded[0]), min(ci[1], bounded[1]))
    return dict(estimate=float(est), se=se, ci=ci, df=float(df), proxy_model=plan.proxy_name,
                residual_variance=plan.proxy_scores, audited_indices=np.asarray(audited, int),
                allocation=counts)


def active_evaluation(X, ood_score, audit, budget=200, K=10, pilot=5, ood_lambda=0.1, alpha=0.05,
                      seed=0, allocation="acq", bounded=None):
    plan = pilot_stage(X, ood_score, audit, K=K, pilot=pilot, seed=seed)
    counts = allocate(plan, budget, ood_lambda, mode=allocation)
    return finish(plan, audit, counts, alpha=alpha, bounded=bounded)


def sampling_probs(sd_hat, ood_score, budget, lam=1.0, alpha=0.3, floor=0.3):
    """Inclusion probabilities p_i ~ sd_hat_i * (1 + lam * ood_rank_i), mixed with uniform (alpha).

    sd_hat: predicted residual sd of the proxy, ood_score: any OOD statistic, expected #audits = budget.
    Use with Poisson sampling and the IPW-PPI estimator mean(f) + mean(xi_i * (y_i - f_i) / p_i).
    """
    N = len(ood_score)
    rk = np.argsort(np.argsort(ood_score)) / N
    u = np.asarray(sd_hat, float) * (1 + lam * rk)
    p = budget * (alpha / N + (1 - alpha) * u / u.sum())
    for _ in range(30):
        p = np.clip(p * budget / p.sum(), floor * budget / N, 1.0)
    return p

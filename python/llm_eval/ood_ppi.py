"""Finite-population PPI and randomized, without-replacement active auditing.

Only query(index) reveals a gold score; all policies use previously observed
labels, historical data and unlabeled current-pool features. Scores are in [0,1].
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm, rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score


def domain_ood_score(X_ref, X_new, seed=0, feature_weights=None):
    """OOF P(target | X), with balanced domain priors. Optional FSDS-weighted
    marginal atypicality (weights aligned to the input feature representation).
    No current gold outcomes enter this function.
    """
    X = np.vstack([X_ref, X_new]); n0 = len(X_ref)
    domain = np.r_[np.zeros(n0, int), np.ones(len(X_new), int)]
    p = np.empty(len(X)); vimp = []
    for tr, te in StratifiedKFold(3, shuffle=True, random_state=seed).split(X, domain):
        m = RandomForestClassifier(n_estimators=50, max_depth=6,
            min_samples_leaf=12, class_weight="balanced", n_jobs=2, random_state=seed)
        m.fit(X[tr], domain[tr]); p[te] = m.predict_proba(X[te])[:, 1]
        vimp.append(m.feature_importances_)
    ood = p[n0:].copy()
    if feature_weights is not None:
        w = np.maximum(np.asarray(feature_weights, float), 0)
        if w.shape != (X.shape[1],) or w.sum() <= 0:
            raise ValueError("FSDS weights must be nonnegative, aligned and nonzero")
        med = np.median(X_ref, axis=0)
        scale = np.maximum(np.quantile(X_ref, .75, axis=0) - np.quantile(X_ref, .25, axis=0),
                           .1 * np.std(X_ref, axis=0) + 1e-8)
        d = (np.minimum(np.abs(X_new - med) / scale, 10) @ (w / w.sum()))
        ood = .5 * ood + .5 * rankdata(d) / len(d)
    return ood, np.mean(vimp, axis=0), roc_auc_score(domain, p)


def historical_lambda(y, proxy):
    """Finite-pool PPI++-style power tuning on independent historical labels."""
    return float(np.clip(np.cov(y, proxy, ddof=1)[0, 1] /
                         max(np.var(proxy, ddof=1), 1e-10), 0, 1))


def interval(theta, variance, alpha=.05):
    half = norm.ppf(1-alpha/2) * np.sqrt(max(float(variance), 0))
    return dict(estimate=float(theta), se=float(np.sqrt(max(variance, 0))),
                lower=float(theta-half), upper=float(theta+half))


def uniform_ppi(proxy, query, budgets, lam, rng):
    """One nested SRS audit path. PPI estimator with finite population correction."""
    n = len(proxy); ids = rng.choice(n, max(budgets), replace=False)
    y = np.array([query(i) for i in ids]); residual = y - lam*proxy[ids]
    return {b: interval(lam*np.mean(proxy) + np.mean(residual[:b]),
                        (1-b/n)*np.var(residual[:b], ddof=1)/b) for b in budgets}


def ood_bins(ood, k=4):
    return np.minimum((rankdata(ood, method="ordinal")*k/(len(ood)+1)).astype(int), k-1)


def proactive_ppi(proxy, sigma, ood, query, budgets, rng, *, policy="ood_residual",
                  gamma=1., exploration=.25, return_trace=False, safe_cs=False):
    """Proactive finite-pool PPI using conditional probabilities, unique labels.

    At t, remaining pool R_t, p_t(i)>0, and visited labels are known. The step
    estimate Z_t = [sum(visited Y) + sum(R_t f) + (Y_i-f_i)/p_t(i)]/N.
    E[Z_t | past] = mean(all Y). Average Z_t for the running PAI estimate.
    The sample variance of Z_t / t estimates the variance of their average
    in expectation (martingale orthogonality, fixed finite pool, fixed horizon).
    Normal intervals are pointwise/asymptotic, NOT confidence sequences.
    """
    f = np.asarray(proxy, float); sigma = np.maximum(np.asarray(sigma, float), .025)
    ood = np.clip(np.asarray(ood, float), 0, 1); n = len(f)
    if not 0 < exploration <= 1 or min(budgets) < 2 or max(budgets) > n:
        raise ValueError("positive exploration and 2 <= budgets <= pool size required")
    if gamma <= -1 or not (f.shape == sigma.shape == ood.shape == (n,)) or not np.all(np.isfinite([f, sigma, ood])) or np.any((f<0)|(f>1)):
        raise ValueError("finite aligned 1D arrays, [0,1] proxy and gamma > -1 required")
    base = {"uniform": np.ones(n), "uncertainty": np.sqrt(f*(1-f))+.025,
            "residual": sigma, "ood_only": .1+ood,
            "ood_residual": sigma*(1+gamma*ood),
            "ood_adaptive": sigma*(1+gamma*ood), "ood_gated": sigma}[policy].copy()
    groups = ood_bins(ood); k = 4
    # Shrinkage estimates of residual inflation by OOD stratum, using only
    # queried scores. Inverse conditional weights reduce within-bin selection tilt.
    weighted_sq = np.zeros(k); weight_sum = np.zeros(k)
    remain = np.ones(n, bool); seen_sum = 0.; pred_sum = float(f.sum())
    steps, trace, results = [], [], {}
    # Optional conservative anytime confidence sequence using bounded martingale
    # increments and a fixed grid of exponential supermartingales (union bound).
    v_bound = 0.; lams = np.geomspace(.01, 32., 21)
    for t in range(1, max(budgets)+1):
        score = base.copy()
        if policy in {"ood_adaptive", "ood_gated"}:
            # Retain a weak prior on OOD-linked residual inflation; let audits
            # revise it. Updates are a heuristic, not a guarantee of optimality.
            mult = np.sqrt((12 + weighted_sq)/(12 + weight_sum))
            prior = 1+gamma*ood if policy=="ood_adaptive" else 1.
            score = sigma*prior*np.clip(mult[groups], .45, 2.5)
        score *= remain; m = n-t+1
        p = (1-exploration)*score/score.sum() + exploration*remain/m
        if safe_cs:
            c = (np.max((1-f[remain])/p[remain])+np.max(f[remain]/p[remain]))/n
            v_bound += c*c/8
        i = int(rng.choice(n, p=p)); y = float(query(i)); r = y-f[i]
        if not 0 <= y <= 1: raise ValueError("gold score must be in [0,1]")
        z = (seen_sum+pred_sum+r/p[i])/n
        steps.append(z)
        if return_trace:
            trace.append(dict(step=t, index=i, probability=float(p[i]), ood=float(ood[i]),
                              proxy=float(f[i]), gold=y, residual=float(r), step_estimate=z,
                              running_estimate=float(np.mean(steps))))
        if policy in {"ood_adaptive", "ood_gated"}:
            w = 1/(m*p[i]); g = groups[i]
            weighted_sq[g] += w*np.clip((r/sigma[i])**2, 0, 25)
            weight_sum[g] += w
        remain[i] = False; seen_sum += y; pred_sum -= f[i]
        if t in budgets:
            results[t] = interval(np.mean(steps), np.var(steps, ddof=1)/t)
            if safe_cs:
                radius = np.min(np.log(2*len(lams)/.05)/lams + lams*v_bound)/t
                results[t].update(cs_lower=max(0., np.mean(steps)-radius),
                                  cs_upper=min(1., np.mean(steps)+radius))
    return (results, trace) if return_trace else results


def neyman_ppi(proxy, sigma, ood, query, budget, rng, k=4):
    """Stratified PPI: OOD strata, approximate Neyman allocation, uniform audits
    within each stratum. The design-based variance uses FPC within strata.
    """
    bins = ood_bins(ood, k); ids = [np.flatnonzero(bins == j) for j in range(k)]
    sizes = np.array([len(x) for x in ids]); n = sizes.sum()
    if budget < 2*k or budget > n or np.any(sizes < 2):
        raise ValueError("budget >= 2*k and at least 2 items per stratum required")
    alloc = np.full(k, 2); weights = np.array([len(x)*np.sqrt(np.mean(sigma[x]**2)) for x in ids])
    desired = 2 + (budget-2*k)*weights/weights.sum()
    while alloc.sum() < budget:
        j = int(np.argmax(np.where(alloc < sizes, desired-alloc, -np.inf))); alloc[j] += 1
    estimate, variance = np.mean(proxy), 0.
    for group, nj, Nh in zip(ids, alloc, sizes):
        chosen = rng.choice(group, nj, replace=False)
        r = np.array([query(i) for i in chosen])-proxy[chosen]
        estimate += Nh/n*np.mean(r)
        variance += (Nh/n)**2 * (1-nj/Nh)*np.var(r, ddof=1)/nj
    return interval(estimate, variance)


def aggregate_sites(estimates, variances, population_sizes, alpha=.05):
    """Federated overall estimate and variance, assuming independent site audits.
    Aggregate point estimates, not feature ranks or p-values, for this estimand.
    """
    w = np.asarray(population_sizes, float); w = w/w.sum()
    return interval(w @ np.asarray(estimates), (w*w) @ np.asarray(variances), alpha)

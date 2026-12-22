"""FSDS with the doubly-robust PO-risk, every nuisance model a random forest.

Self-contained (only numpy / scikit-learn) so it can be imported from the
RLVR experiments in ``rlvr_porisk/`` as well as the tabular benchmarks.

Setting: two batches stacked as (X, Y, W) with W = 0 for the existing batch
and W = 1 for the new batch.  The DR pseudo-outcome

    phi(Z) = mu1(X) - mu0(X) + (W - pi(X)) / (pi(X)(1 - pi(X))) * (Y - mu_W(X))

is unbiased for the conditional shift tau(X) = E[Y|X,W=1] - E[Y|X,W=0] when
either the outcome models (mu0, mu1) or the propensity model pi is correct.
The PO-risk of a shift model tau_hat is E[(phi(Z) - tau_hat(X))^2].

Nuisance models (all random forests):
    mu0, mu1 : RandomForestRegressor   (outcome models, one per batch)
    pi       : RandomForestClassifier  (propensity / domain classifier)
    tau      : RandomForestRegressor   (pseudo-outcome model, phi ~ X)
    nu_j     : RandomForestRegressor for continuous X_j | X_-j,
               RandomForestClassifier for discrete X_j | X_-j

Variable importance:
    porisk_permucate_vimp : conditional-permutation increase of the PO-risk
    porisk_loco_vimp      : leave-one-covariate-out increase of the PO-risk
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split


@dataclass
class RFConfig:
    n_estimators: int = 150
    max_depth: int | None = None
    n_jobs: int = -1
    leaf_scale: float = 0.5


def _leaf(n, cfg: RFConfig):
    return max(1, int(round(np.sqrt(n) * cfg.leaf_scale)))


def rf_regressor(n, p, seed, cfg: RFConfig = RFConfig()):
    return RandomForestRegressor(
        n_estimators=cfg.n_estimators,
        max_features=max(1, int(round(p / 3))),
        min_samples_leaf=_leaf(n, cfg),
        max_depth=cfg.max_depth,
        random_state=seed,
        n_jobs=cfg.n_jobs,
    )


def rf_classifier(n, p, seed, cfg: RFConfig = RFConfig()):
    return RandomForestClassifier(
        n_estimators=cfg.n_estimators,
        max_features="sqrt",
        min_samples_leaf=_leaf(n, cfg),
        max_depth=cfg.max_depth,
        random_state=seed,
        n_jobs=cfg.n_jobs,
    )


def dr_pseudo_outcome(Y, W, mu0, mu1, pi, clip=1e-2):
    pi = np.clip(pi, clip, 1 - clip)
    mu_w = np.where(W == 1, mu1, mu0)
    return mu1 - mu0 + (W - pi) / (pi * (1 - pi)) * (Y - mu_w)


def po_risk(tau, Y, W, mu0, mu1, pi, clip=1e-2):
    phi = dr_pseudo_outcome(Y, W, mu0, mu1, pi, clip)
    return float(np.mean((phi - tau) ** 2))


def infer_feature_types(X, max_levels=5):
    return [
        "discrete" if np.unique(X[:, j]).size <= max_levels else "continuous"
        for j in range(X.shape[1])
    ]


def _proba_pos(clf, X):
    proba = clf.predict_proba(X)
    if proba.shape[1] == 1:
        return np.full(X.shape[0], float(clf.classes_[0] == 1))
    return proba[:, list(clf.classes_).index(1)]


@dataclass
class PORiskNuisance:
    mu0: RandomForestRegressor
    mu1: RandomForestRegressor
    pi: RandomForestClassifier
    tau: RandomForestRegressor
    clip: float

    def predict(self, X):
        mu0 = self.mu0.predict(X)
        mu1 = self.mu1.predict(X)
        pi = np.clip(_proba_pos(self.pi, X), self.clip, 1 - self.clip)
        return mu0, mu1, pi


def fit_porisk_nuisance(X, Y, W, seed=2026, clip=1e-2, cfg: RFConfig = RFConfig()):
    """Fit mu0, mu1, pi on (X, Y, W) and the pseudo-outcome model tau.

    The pseudo-outcomes used to train tau are cross-fitted (2-fold) so tau is
    not trained on pseudo-outcomes built from in-sample nuisance predictions.
    """
    X = np.asarray(X, float)
    Y = np.asarray(Y, float).ravel()
    W = np.asarray(W, int).ravel()
    n, p = X.shape
    mu0 = rf_regressor((W == 0).sum(), p, seed, cfg).fit(X[W == 0], Y[W == 0])
    mu1 = rf_regressor((W == 1).sum(), p, seed + 1, cfg).fit(X[W == 1], Y[W == 1])
    pi = rf_classifier(n, p, seed + 2, cfg).fit(X, W)

    phi = np.zeros(n)
    folds = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed + 3)
    for tr, te in folds.split(X, W):
        m0 = rf_regressor((W[tr] == 0).sum(), p, seed + 4, cfg).fit(X[tr][W[tr] == 0], Y[tr][W[tr] == 0])
        m1 = rf_regressor((W[tr] == 1).sum(), p, seed + 5, cfg).fit(X[tr][W[tr] == 1], Y[tr][W[tr] == 1])
        e = rf_classifier(len(tr), p, seed + 6, cfg).fit(X[tr], W[tr])
        phi[te] = dr_pseudo_outcome(Y[te], W[te], m0.predict(X[te]), m1.predict(X[te]), _proba_pos(e, X[te]), clip)
    tau = rf_regressor(n, p, seed + 7, cfg).fit(X, phi)
    return PORiskNuisance(mu0=mu0, mu1=mu1, pi=pi, tau=tau, clip=clip)


def _split(X, Y, W, test_size, seed):
    return train_test_split(X, Y, W, test_size=test_size, stratify=W, random_state=seed)


def porisk_permucate_vimp(
    X, Y, W, n_perm=25, test_size=0.5, seed=2026, clip=1e-2, cfg: RFConfig = RFConfig()
):
    """PermuCATE on the PO-risk with random-forest nuisances.

    For feature j, X_j on the test split is replaced by nu_j(X_-j) + permuted
    residual (continuous) or a draw from the RF conditional class
    probabilities (discrete); the importance is the mean PO-risk increase.
    """
    X = np.asarray(X, float)
    Y = np.asarray(Y, float).ravel()
    W = np.asarray(W, int).ravel()
    X_tr, X_te, Y_tr, Y_te, W_tr, W_te = _split(X, Y, W, test_size, seed)
    n_tr, p = X_tr.shape
    rng = np.random.default_rng(seed)

    nuis = fit_porisk_nuisance(X_tr, Y_tr, W_tr, seed=seed, clip=clip, cfg=cfg)
    mu0, mu1, pi = nuis.predict(X_te)
    phi = dr_pseudo_outcome(Y_te, W_te, mu0, mu1, pi, clip)
    tau_te = nuis.tau.predict(X_te)
    risk0 = float(np.mean((phi - tau_te) ** 2))

    types = infer_feature_types(X_tr)
    vimp = np.zeros(p)
    vimp_sd = np.zeros(p)
    for j in range(p):
        X_mj_tr = np.delete(X_tr, j, axis=1)
        X_mj_te = np.delete(X_te, j, axis=1)
        q = max(1, p - 1)
        if types[j] == "continuous":
            nu = rf_regressor(n_tr, q, seed + 100 + j, cfg).fit(X_mj_tr, X_tr[:, j])
            nu_hat = nu.predict(X_mj_te)
            resid = X_te[:, j] - nu_hat
        else:
            levels, codes = np.unique(X_tr[:, j], return_inverse=True)
            nu = rf_classifier(n_tr, q, seed + 100 + j, cfg).fit(X_mj_tr, codes)
            proba = nu.predict_proba(X_mj_te)
            cdf = np.cumsum(proba, axis=1)
        deltas = np.zeros(n_perm)
        for k in range(n_perm):
            X_perm = X_te.copy()
            if types[j] == "continuous":
                X_perm[:, j] = nu_hat + rng.permutation(resid)
            else:
                u = rng.random(X_te.shape[0])[:, None]
                drawn = nu.classes_[np.minimum((u > cdf).sum(axis=1), len(nu.classes_) - 1)]
                X_perm[:, j] = levels[drawn]
            deltas[k] = np.mean((phi - nuis.tau.predict(X_perm)) ** 2) - risk0
        vimp[j] = deltas.mean()
        vimp_sd[j] = deltas.std(ddof=1) if n_perm > 1 else 0.0

    return {
        "vimp": vimp,
        "vimp_sd": vimp_sd,
        "rank": np.argsort(-vimp),
        "po_risk": risk0,
        "var_phi": float(np.var(phi)),
        "po_r2": float(1.0 - risk0 / max(np.var(phi), 1e-12)),
        "nuisance": nuis,
    }


def porisk_loco_vimp(X, Y, W, test_size=0.5, seed=2026, clip=1e-2, cfg: RFConfig = RFConfig()):
    """LOCO on the PO-risk: refit the RF pseudo-outcome model without X_j.

    The nuisances (mu0, mu1, pi) and therefore the pseudo-outcomes are shared
    across j so the importance isolates tau's dependence on X_j.
    """
    X = np.asarray(X, float)
    Y = np.asarray(Y, float).ravel()
    W = np.asarray(W, int).ravel()
    X_tr, X_te, Y_tr, Y_te, W_tr, W_te = _split(X, Y, W, test_size, seed)
    n_tr, p = X_tr.shape
    nuis = fit_porisk_nuisance(X_tr, Y_tr, W_tr, seed=seed, clip=clip, cfg=cfg)
    mu0_tr, mu1_tr, pi_tr = nuis.predict(X_tr)
    phi_tr = dr_pseudo_outcome(Y_tr, W_tr, mu0_tr, mu1_tr, pi_tr, clip)
    mu0, mu1, pi = nuis.predict(X_te)
    phi = dr_pseudo_outcome(Y_te, W_te, mu0, mu1, pi, clip)
    risk0 = float(np.mean((phi - nuis.tau.predict(X_te)) ** 2))
    vimp = np.zeros(p)
    for j in range(p):
        keep = np.delete(np.arange(p), j)
        tau_j = rf_regressor(n_tr, len(keep), seed + 7, cfg).fit(X_tr[:, keep], phi_tr)
        vimp[j] = np.mean((phi - tau_j.predict(X_te[:, keep])) ** 2) - risk0
    return {"vimp": vimp, "rank": np.argsort(-vimp), "po_risk": risk0, "var_phi": float(np.var(phi))}


def rf_domain_vimp(X, W, seed=2026, cfg: RFConfig = RFConfig()):
    """Covariate-shift reference: impurity importance of an RF domain classifier."""
    X = np.asarray(X, float)
    clf = rf_classifier(X.shape[0], X.shape[1], seed, cfg).fit(X, np.asarray(W, int))
    return clf.feature_importances_


def selection_metrics(scores, true_idx, p):
    scores = np.asarray(scores, float)
    true_idx = np.asarray(true_idx, int)
    k = len(true_idx)
    sel = set(np.argsort(-scores)[:k].tolist())
    truth = set(true_idx.tolist())
    tp = len(sel & truth)
    prec = tp / k if k else 0.0
    rec = tp / len(truth) if truth else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    out = {"TP": tp, "FP": k - tp, "FN": len(truth) - tp, "precision": prec, "recall": rec, "F1": f1}
    member = np.zeros(p, int)
    member[true_idx] = 1
    out["selection_AUC"] = float(roc_auc_score(member, scores)) if 0 < k < p else float("nan")
    return out

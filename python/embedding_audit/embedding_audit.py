"""Minimal embedding information audit (notes E1, E2, E4): recoverability, incremental risk, learning curves.

All risks are held-out (K-fold out-of-fold) log loss for a binary Y or squared error for regression; skill U = 1 - R/R(null),
increment Delta(B|S) = R(S) - R(S+B) with a paired bootstrap over test rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, RidgeCV
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

EPS = 1e-6
LINEAR_C = 0.01


def qnorm(M):
    """Column-wise rank -> normal scores (label-free), so skewed ratio/count meta-features are usable by linear heads."""
    M = np.asarray(M, float)
    return np.column_stack([norm.ppf((rankdata(c) - .5) / len(c)) for c in M.T])


def folds(y, k=5, seed=0, task="binary"):
    cv = StratifiedKFold(k, shuffle=True, random_state=seed) if task == "binary" else KFold(k, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y))


def group_folds(groups, seed=0, k=5):
    """K-fold with whole groups (e.g. identical texts, 50-sentence blocks) held out together; group order shuffled by seed."""
    u = np.unique(groups); lab = dict(zip(u, np.random.default_rng(seed).permutation(len(u))))
    g = np.array([lab[x] for x in groups])
    return list(GroupKFold(k).split(g, g, g))


def cluster_increment(loss_base, loss_with, groups, B=2000, seed=0):
    """Delta = R(S) - R(S+B) with a paired bootstrap over clusters (rows sharing a group are resampled together)."""
    d = np.asarray(loss_base) - np.asarray(loss_with); u, inv = np.unique(groups, return_inverse=True)
    s = np.bincount(inv, d); c = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed); bs = np.empty(B)
    for b in range(B):
        i = rng.integers(0, len(u), len(u)); bs[b] = s[i].sum() / c[i].sum()
    return dict(delta=d.mean(), lo=np.quantile(bs, .025), hi=np.quantile(bs, .975), rel=d.mean() / np.mean(loss_base))


def _pca_block(n_pc, dz):
    """PCA on the first dz columns (the embedding block), meta-features pass through; dz=None: PCA on everything; dz=0: no PCA."""
    if dz == 0:
        return "passthrough"
    if dz is None:
        return PCA(n_pc, random_state=0)
    return ColumnTransformer([("z", PCA(n_pc, random_state=0), slice(0, dz)), ("m", "passthrough", slice(dz, None))])


def make_head(head, task, n_pc=30, dz=None):
    if task == "binary":
        if head == "linear":
            return make_pipeline(StandardScaler(), LogisticRegression(C=LINEAR_C, max_iter=200, tol=1e-3))
        return make_pipeline(_pca_block(n_pc, dz), HistGradientBoostingClassifier(max_iter=150, learning_rate=.06, max_depth=3, random_state=0))
    if head == "linear":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 11)))
    return make_pipeline(_pca_block(n_pc, dz), HistGradientBoostingRegressor(max_iter=100, learning_rate=.06, max_depth=3, random_state=0))


def _fit_predict(head, task, Xtr, ytr, Xte, dz=None):
    m = make_head(head, task, dz=dz).fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1] if task == "binary" else m.predict(Xte)


def row_loss(y, p, task):
    if task == "binary":
        p = np.clip(p, EPS, 1 - EPS)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return (y - p) ** 2


def oof_loss(X, y, fold_idx, head="linear", task="binary", dz=None):
    """Out-of-fold per-row loss of a probe on feature matrix X (null = train mean on the same folds is returned by null_loss)."""
    p = np.empty(len(y))
    for tr, te in fold_idx:
        p[te] = _fit_predict(head, task, X[tr], y[tr], X[te], dz)
    return row_loss(y, p, task), p


def null_loss(y, fold_idx, task="binary"):
    p = np.empty(len(y))
    for tr, te in fold_idx:
        p[te] = y[tr].mean()
    return row_loss(y, p, task)


def increment(loss_base, loss_with, B=2000, seed=0):
    """Delta = R(S) - R(S+B) (positive = block B helps), mean, 95% paired-bootstrap CI over rows, and relative gain."""
    d = np.asarray(loss_base) - np.asarray(loss_with)
    rng = np.random.default_rng(seed)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])
    return dict(delta=d.mean(), lo=np.quantile(bs, .025), hi=np.quantile(bs, .975), rel=d.mean() / np.mean(loss_base))


def risk_table(views, y, fold_idx, head="linear", task="binary"):
    out = {"null": null_loss(y, fold_idx, task)}
    for name, X in views.items():
        out[name], _ = oof_loss(X, y, fold_idx, head, task)
    return out


def recoverability(Z, M, names, train, test, alphas=(0.1, 1.0, 10.0)):
    """E1: U_j(Z) = 1 - MSE(M_j | Z) / MSE(train mean) on held-out rows, multi-output.

    linear: ridge with a per-target penalty (RidgeCV); nonlinear: RBF kernel ridge with a per-target penalty picked on an inner split.
    """
    from sklearn.kernel_ridge import KernelRidge

    sc = StandardScaler().fit(Z[train]); A, B = sc.transform(Z[train]), sc.transform(Z[test])
    mu = M[train].mean(0); Yt = M[train] - mu; Yte = M[test] - mu
    v0 = (Yte ** 2).mean(0)
    lin = RidgeCV(alphas=np.logspace(0, 4, 9), alpha_per_target=True).fit(A, Yt)
    U_lin = 1 - ((Yte - lin.predict(B)) ** 2).mean(0) / v0
    g = 1.0 / A.shape[1]
    rng = np.random.default_rng(0); perm = rng.permutation(len(A)); cut = int(.8 * len(A)); i1, i2 = perm[:cut], perm[cut:]
    inner = np.stack([((Yt[i2] - KernelRidge(kernel="rbf", gamma=g, alpha=al).fit(A[i1], Yt[i1]).predict(A[i2])) ** 2).mean(0) for al in alphas])
    best = inner.argmin(0)
    preds = np.stack([KernelRidge(kernel="rbf", gamma=g, alpha=al).fit(A, Yt).predict(B) for al in alphas])
    P = preds[best, :, np.arange(M.shape[1])].T
    U_nl = 1 - ((Yte - P) ** 2).mean(0) / v0
    return pd.DataFrame(dict(feature=names, U_linear=U_lin, U_nonlinear=U_nl, test_var=v0))


def stacked_screen(offset_logit, y, m_j, fold_idx, B=1000):
    """Cheap per-feature increment given a baseline logit: logistic recalibration [offset] vs [offset, m_j] on the same folds."""
    def run(F):
        p = np.empty(len(y))
        for tr, te in fold_idx:
            p[te] = LogisticRegression(C=1e6, max_iter=200).fit(F[tr], y[tr]).predict_proba(F[te])[:, 1]
        return row_loss(y, p, "binary")
    base = run(offset_logit[:, None])
    with_j = run(np.c_[offset_logit, m_j])
    return increment(base, with_j, B)


def learning_curve(views, y, train, test, budgets, reps=5, head="linear", task="binary", seed=0, dz=None):
    rng = np.random.default_rng(seed)
    rows = []
    for b in budgets:
        for r in range(reps):
            sub = rng.choice(train, min(b, len(train)), replace=False)
            if task == "binary" and (y[sub].min() == y[sub].max()):
                continue
            for name, X in views.items():
                p = _fit_predict(head, task, X[sub], y[sub], X[test], dz if name != 'M' else 0)
                rows.append(dict(budget=b, rep=r, view=name, risk=row_loss(y[test], p, task).mean()))
    return pd.DataFrame(rows)

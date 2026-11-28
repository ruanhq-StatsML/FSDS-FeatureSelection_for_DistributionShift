"""Off-the-shelf screening / selection baselines on a single labelled batch (X, y).

Score-type methods return one score per feature (usable per batch, then combined across batches); joint selectors return
a support of at most k features. Packages: dcor (distance correlation), abess (best-subset), tppis (Tanaka-Matsui 2023
TPPIS, third-party port), pyHSICLasso (block HSIC lasso), scikit-learn (f_regression, ElasticNet).
Usage: from screening_methods import SCORES, JOINT, screen
"""

import numpy as np
from scipy.linalg import orth
from sklearn.feature_selection import f_regression
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler

PACKAGES = {
    "sis": "scikit-learn f_regression",
    "csis": "closed-form partial correlation (scipy)",
    "dc_sis": "dcor.distance_correlation (PyPI dcor)",
    "interaction_pursuit": "SIS on (x-mean)^2 vs (y-mean)^2 (scikit-learn)",
    "elastic_net": "scikit-learn ElasticNet",
    "abess": "PyPI abess (best-subset, screening_size)",
    "tppis": "PyPI tppis 0.1.1 (single-author port of Tanaka & Matsui 2023)",
    "hsic": "PyPI pyHSICLasso (block HSIC lasso)",
}


def topk(scores, k):
    return np.argsort(-np.nan_to_num(scores, nan=-np.inf), kind="stable")[:k]


def sis(X, y):
    return f_regression(X, y)[0]


def csis(X, y, C):
    """Squared partial correlations given observed controls C (no PCA on X)."""
    Q = orth(np.column_stack([np.ones(len(y)), C]))
    A, b = Q.T @ X, Q.T @ y
    xy = X.T @ y - A.T @ b
    xx = np.einsum("ij,ij->j", X, X) - np.einsum("ij,ij->j", A, A)
    yy = y @ y - b @ b
    return np.divide(xy**2, xx * yy, out=np.zeros(X.shape[1]), where=(xx > 0) & (yy > 0))


def dc_sis(X, y):
    import dcor

    return np.array([dcor.distance_correlation(x, y) for x in X.T])


def interaction_pursuit(X, y):
    return sis((X - X.mean(axis=0)) ** 2, (y - y.mean()) ** 2)


def coef_support(coef, k):
    active = np.flatnonzero(np.abs(coef) > 1e-12)
    return active[topk(np.abs(coef[active]), k)]


def elastic_net(X, y, k, alpha=0.01, l1_ratio=0.5):
    model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=3000)
    return coef_support(model.fit(StandardScaler().fit_transform(X), y).coef_, k)


def abess_select(X, y, k, screening_size=2000):
    from abess.linear import LinearRegression

    if k >= len(y):
        raise ValueError("ABESS requires k < n for unregularized subset regression")
    L = min(screening_size, X.shape[1] - 1)
    model = LinearRegression(support_size=[k], screening_size=L if L > k else -1)
    return coef_support(model.fit(StandardScaler().fit_transform(X), y).coef_, k)


def tppis_select(X, y, k, d=10, alpha=0.4):
    from tppis import TPPIS

    return TPPIS(d=d, alpha=alpha, k=k).fit(X, y).get_support(indices=True)


def hsic_select(X, y, k, B=20, M=3):
    from pyHSICLasso import HSICLasso

    model = HSICLasso()
    model.input(X, y)
    model.regression(k, B=B, M=M, n_jobs=1)
    return np.asarray(model.get_index())


SCORES = {"sis": sis, "csis": csis, "dc_sis": dc_sis, "interaction_pursuit": interaction_pursuit}
JOINT = {"elastic_net": elastic_net, "abess": abess_select, "tppis": tppis_select, "hsic": hsic_select}


def screen(X, y, method="sis", k=500, **params):
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float).ravel()
    if X.ndim != 2 or X.shape[0] != len(y) or not 0 <= k <= X.shape[1]:
        raise ValueError("Require aligned X/y and 0 <= k <= p")
    if k == 0:
        return np.empty(0, dtype=int)
    if method in SCORES:
        return topk(SCORES[method](X, y, **params), k)
    return np.asarray(JOINT[method](X, y, k, **params), dtype=int)[:k]

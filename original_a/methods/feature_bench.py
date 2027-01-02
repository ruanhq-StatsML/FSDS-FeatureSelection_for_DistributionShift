"""Selected original FSDS benchmark functions.
Source python/benchmark_ultrahigh_dim.py (Git blob 3e0e14bec87676c2556390898056d1a48e4a11f6).
Default jobs set to one and DataFix budget parameterized. Torch inference is handled separately by the NumPy port.
"""
from pathlib import Path
import sys, numpy as np
from sklearn.ensemble import RandomForestClassifier
BASE=Path(__file__).resolve().parent
sys.path[0:0]=[str(BASE/'df'),str(BASE/'vendor')]
N_JOBS=1
def rf_clf(seed, n_estimators=150, n_jobs=N_JOBS, n=1000):
    return RandomForestClassifier(
        n_estimators=n_estimators, max_features="sqrt", min_samples_leaf=max(1, int(round(np.sqrt(n) / 2))),
        n_jobs=n_jobs, random_state=seed,
    )


def rf_reg(seed, n_estimators=100, n_jobs=N_JOBS):
    return RandomForestRegressor(
        n_estimators=n_estimators, max_features="sqrt", min_samples_leaf=5, n_jobs=n_jobs, random_state=seed
    )


def rf_domain_importance(X, W, seed, n_estimators=300):
    return rf_clf(seed, n_estimators=n_estimators, n=len(X)).fit(X, W).feature_importances_


def rfdom_shadow(X, W, seed):
    rng = np.random.default_rng(seed)
    p = X.shape[1]
    shadow = np.apply_along_axis(rng.permutation, 0, X)
    imp = rf_clf(seed, 300, n=len(X)).fit(np.hstack([X, shadow]), W).feature_importances_
    return imp[:p] - imp[p:].max()


def rfdom_pimp(X, W, seed, n_null=30):
    base = rf_clf(seed, 100, n=len(X)).fit(X, W).feature_importances_
    rng = np.random.default_rng(seed + 7)
    null = np.empty((n_null, X.shape[1]))
    for r in range(n_null):
        null[r] = rf_clf(seed + 11 + r, 100, n=len(X)).fit(X, rng.permutation(W)).feature_importances_
    return (base - null.mean(0)) / (null.std(0) + 1e-12)


def rfdom_boruta(X, W, seed, n_iter=15):
    rng = np.random.default_rng(seed)
    p = X.shape[1]
    hits, cum = np.zeros(p), np.zeros(p)
    for it in range(n_iter):
        shadow = np.apply_along_axis(rng.permutation, 0, X)
        imp = rf_clf(seed + it, 100, n=len(X)).fit(np.hstack([X, shadow]), W).feature_importances_
        hits += imp[:p] > imp[p:].max()
        cum += imp[:p]
    return hits + cum / (cum.max() + 1e-12) * 1e-3


def datafix_locate(X1, X2, seed, trees=150, folds=5):
    from datafix import DFLocate

    n = len(X1) + len(X2)
    loc = DFLocate(
        estimator=RandomForestClassifier(
            max_depth=5, n_estimators=trees, min_samples_leaf=max(1, round(np.sqrt(n) // 2)),
            max_features="sqrt", random_state=seed,
        ),
        cv=folds, test_size=None, random_state=seed, verbose=False, n_jobs=N_JOBS,
    )
    loc.shift_location(X1, X2)
    return np.asarray(loc.importances_, dtype=float).ravel(), np.asarray(loc.mask_, dtype=int).ravel()


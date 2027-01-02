from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional, Literal
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from econml.dml import CausalForestDML
from utils_temporal import _get_temporal_splits, block_permute

def _as_1d(x): return np.asarray(x).reshape(-1)
def _safe_normalize(v):
    v = np.asarray(v, dtype=float)
    s = float(np.sum(v))
    return v / s if np.isfinite(s) and s > 0 else np.zeros_like(v)

# ============================================================
# Method A: CausalForestDML (Temporal-Aware)
# ============================================================
def fit_cf_importance(
    X, Y, W, *, seed=0, n_estimators=300, min_samples_leaf=10,
    isolation_size=5, normalize=True, nuisance_trees=200,
):
    X, Y, W = np.asarray(X), _as_1d(Y), _as_1d(W)
    n, p = X.shape
    cv_t = _get_temporal_splits(n, n_splits=3, isolation_size=isolation_size)
    discrete_treatment = bool(np.unique(W).size <= 2 and np.all(np.isin(np.unique(W), (0, 1))))
    if discrete_treatment:
        W_fit, model_t = W.astype(int), LogisticRegression(solver="lbfgs", max_iter=2000, random_state=seed)
    else:
        W_fit, model_t = W.astype(float), RandomForestRegressor(n_estimators=max(nuisance_trees // 2, 10), min_samples_leaf=5, random_state=seed, n_jobs=-1)

    model_y = RandomForestRegressor(n_estimators=nuisance_trees, min_samples_leaf=5, random_state=seed, n_jobs=-1)
    cf = CausalForestDML(
        model_y=model_y, model_t=model_t,
        n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
        discrete_treatment=discrete_treatment,
        cv=cv_t, random_state=seed,
    )
    cf.fit(Y=Y, T=W_fit, X=X)
    imp = np.asarray(cf.feature_importances_, dtype=float)[:p]
    return _safe_normalize(imp) if normalize else imp

# ============================================================
# Method B: LOCO R-risk (Temporal-Aware)
# ============================================================
def _crossfit_nuisances(X, Y, W, *, seed=0, n_splits=3, isolation_size=5, clip_e=0.01):
    X, Y, W = np.asarray(X), _as_1d(Y), _as_1d(W).astype(int)
    n, p = X.shape
    splits = _get_temporal_splits(n, n_splits=n_splits, isolation_size=isolation_size)
    model_m = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=seed, n_jobs=-1)
    model_e = LogisticRegression(solver="lbfgs", max_iter=2000, random_state=seed)
    m_hat, e_hat = np.zeros(n), np.zeros(n)
    for tr, te in splits:
        m_fold = model_m.__class__(**model_m.get_params())
        m_fold.fit(X[tr], Y[tr])
        m_hat[te] = m_fold.predict(X[te])
        e_fold = LogisticRegression(**model_e.get_params())
        e_fold.fit(X[tr], W[tr])
        e_hat[te] = e_fold.predict_proba(X[te])[:, 1]
    return m_hat, np.clip(e_hat, clip_e, 1.0 - clip_e)

def _fit_tau_rlearner_weighted(X, Y_tilde, W_tilde, *, seed=0, clip_wtilde=1e-3):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    Y_tilde, W_tilde = _as_1d(Y_tilde), _as_1d(W_tilde)
    mask = np.abs(W_tilde) > clip_wtilde
    if np.sum(mask) < max(30, X.shape[1] + 5):
        class _Zero:
            def predict(self, X_): return np.zeros(X_.shape[0], dtype=float)
        return _Zero()
    z = Y_tilde[mask] / W_tilde[mask]
    weights = W_tilde[mask] ** 2
    tau_model = Pipeline(steps=[
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("ridge", Ridge(alpha=1.0, random_state=seed)),
    ])
    tau_model.fit(X[mask], z, ridge__sample_weight=weights)
    return tau_model

def r_risk(Y_tilde, W_tilde, tau_hat):
    return float(np.mean((_as_1d(Y_tilde) - _as_1d(W_tilde) * _as_1d(tau_hat)) ** 2))

def importance_loco_r_risk(
    X, Y, W, *, seed=0, n_splits=3, isolation_size=5,
    clip_e=0.01, clip_wtilde=1e-3, normalize=False,
):
    X, Y, W = np.asarray(X), _as_1d(Y), _as_1d(W).astype(int)
    m_hat, e_hat = _crossfit_nuisances(X, Y, W, seed=seed, n_splits=n_splits,
                                       isolation_size=isolation_size, clip_e=clip_e)
    # TimeSeriesSplit never puts the first block in a test fold, so it has no out-of-fold nuisances.
    covered = np.zeros(len(Y), dtype=bool)
    for _, te in _get_temporal_splits(len(Y), n_splits=n_splits, isolation_size=isolation_size):
        covered[te] = True
    X, Y, W, m_hat, e_hat = X[covered], Y[covered], W[covered], m_hat[covered], e_hat[covered]
    Y_tilde, W_tilde = Y - m_hat, W - e_hat
    tau_full = _fit_tau_rlearner_weighted(X, Y_tilde, W_tilde, seed=seed, clip_wtilde=clip_wtilde)
    risk_full = r_risk(Y_tilde, W_tilde, tau_full.predict(X))
    p = X.shape[1]
    imps = np.zeros(p, dtype=float)
    for j in range(p):
        X_minus = np.delete(X, j, axis=1)
        tau_j = _fit_tau_rlearner_weighted(X_minus, Y_tilde, W_tilde, seed=seed + 17 * (j + 1), clip_wtilde=clip_wtilde)
        imps[j] = r_risk(Y_tilde, W_tilde, tau_j.predict(X_minus)) - risk_full
    return _safe_normalize(imps) if normalize else imps

# ============================================================
# CFPerm Wrapper: Block Permutation Test
# ============================================================
VimpMethod = Literal["cf_feature_importance", "loco_r_risk"]

@dataclass
class CFPermResult:
    feature_names: list
    imp_observed: pd.Series
    p_values: pd.Series
    q1_upper: pd.Series
    cross_threshold_q2: float
    rejected_features: list
    perm_importances: np.ndarray
    method: str

def cfperm_feature_pvals(
    X, Y, W,
    *, feature_names=None, method="cf_feature_importance",
    n_perm=200,
    isolation_size=5, 
    block_size=5, 
    q1=0.99, q2=0.95, seed=0,
    n_estimators=300, min_samples_leaf=10, normalize_importance=True,
    n_splits=3, clip_e=0.01, clip_wtilde=1e-3, verbose=False, nuisance_trees=200,
):
    rng = np.random.default_rng(seed)
    X, Y, W = np.asarray(X), _as_1d(Y), _as_1d(W).astype(int)
    n, p = X.shape
    if feature_names is None: feature_names = [f"X{j+1}" for j in range(p)]
    def compute_importance(X_, Y_, W_, seed_):
        if method == "cf_feature_importance":
            return fit_cf_importance(X_, Y_, W_, seed=seed_, n_estimators=n_estimators,
                                     min_samples_leaf=min_samples_leaf, isolation_size=isolation_size,
                                     normalize=normalize_importance, nuisance_trees=nuisance_trees)
        elif method == "loco_r_risk":
            return importance_loco_r_risk(X_, Y_, W_, seed=seed_, n_splits=n_splits,
                                          isolation_size=isolation_size, clip_e=clip_e,
                                          clip_wtilde=clip_wtilde, normalize=False)
    imp_obs = compute_importance(X, Y, W, seed_=seed)
    perm_imps = np.zeros((p, n_perm), dtype=float)
    #should not block permutation for the assignment!
    for b in range(n_perm):
        Wb = rng.permutation(W)
        perm_imps[:, b] = compute_importance(X, Y, Wb, seed_=seed + 10000 + b)
        if verbose:
            print(b)
    pvals = np.sum(perm_imps >= imp_obs[:, None], axis=1) / n_perm
    q1_upper = np.quantile(perm_imps, q=q1, axis=1)
    cross_thr = float(np.quantile(q1_upper, q=q2))
    rejected = [feature_names[j] for j in range(p) if imp_obs[j] > cross_thr]

    return CFPermResult(
        feature_names=feature_names,
        imp_observed=pd.Series(imp_obs, index=feature_names, name="importance_observed"),
        p_values=pd.Series(pvals, index=feature_names, name="p_value"),
        q1_upper=pd.Series(q1_upper, index=feature_names, name=f"perm_q{q1}_upper"),
        cross_threshold_q2=cross_thr,
        rejected_features=rejected,
        perm_importances=perm_imps,
        method=method,
    )
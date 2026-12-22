"""OOD_shap_wrapper: shap.TreeExplainer on the pseudo-outcome regression.

Same calling convention as ``ood_vimp_wrapper`` in ``OOD_vimp_wrapper.py``:
``df1`` is the reference batch, ``df2`` the new batch, each a 2-D array whose
last column is the outcome Y.  The result is one plain dict.

Pipeline (nothing but the pseudo-outcome regression and shap.TreeExplainer):

    1. stack the batches, W = 0 for df1 and W = 1 for df2, stratified train/test split
    2. nuisances on train: mu0, mu1 (outcome models per batch), pi (batch classifier)
    3. doubly-robust pseudo-outcome
           phi = mu1 - mu0 + (W - pi) / (pi (1 - pi)) * (Y - mu_W)
       (cross-fitted on train), then the pseudo-outcome regression tau = fit(X, phi)
    4. shap.TreeExplainer(tau) explains the OOD score tau_hat(x) = E[phi | X = x]
    5. held-out PO-risk / PO R^2 and the average shift decide whether to trust it

Models come from a registry with the ``ModelRegistry`` contract of
``model_registry_class.py``: ``registry[name]["fit"](X, Y, seed=...)`` and
``registry[name]["predict"](fit, X_new)`` (the classifier predicts P(class 1)).
The tau model must be a tree model (rf_regressor, xgb_regressor).  If
``model_registry`` is None a self-contained random-forest registry with the same
contract and hyper-parameters is used, so this file runs on its own.
"""
from __future__ import annotations

import numpy as np
import shap
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import StratifiedKFold, train_test_split


def default_registry(ntree=150, n_jobs=-1):
    def rf_reg_fit(X, Y, seed=None):
        X = np.asarray(X, float)
        n, p = X.shape
        return RandomForestRegressor(
            n_estimators=ntree, max_features=max(1, round(p / 3)),
            min_samples_leaf=max(1, round(np.sqrt(n) / 2)), random_state=seed, n_jobs=n_jobs,
        ).fit(X, np.asarray(Y, float).ravel())

    def rf_clf_fit(X, Y, seed=None):
        X = np.asarray(X, float)
        n, p = X.shape
        return RandomForestClassifier(
            n_estimators=ntree, max_features="sqrt",
            min_samples_leaf=max(1, round(np.sqrt(n) / 2)), random_state=seed, n_jobs=n_jobs,
        ).fit(X, np.asarray(Y).ravel())

    def reg_predict(fit, X_new):
        return np.asarray(fit.predict(np.asarray(X_new, float)), float).ravel()

    def clf_predict(fit, X_new):
        proba = fit.predict_proba(np.asarray(X_new, float))
        classes = list(fit.classes_)
        return proba[:, classes.index(1)] if 1 in classes else np.zeros(len(proba))

    return {
        "rf_regressor": {"name": "rf_regressor", "fit": rf_reg_fit, "predict": reg_predict},
        "rf_classifier": {"name": "rf_classifier", "fit": rf_clf_fit, "predict": clf_predict},
    }


def _tree_model(fit_obj):
    if isinstance(fit_obj, tuple):
        fit_obj = fit_obj[0]
    if isinstance(fit_obj, dict):
        raise TypeError("shap.TreeExplainer needs a tree model (random forest / xgboost), got a wrapped non-tree fit")
    return fit_obj


def _tree_shap(model, X, class_label=1):
    ex = shap.TreeExplainer(model)
    sv = ex.shap_values(X, check_additivity=False)
    base = np.atleast_1d(ex.expected_value)
    if isinstance(sv, list):
        sv = sv[-1]
        base = base[-1]
    elif np.ndim(sv) == 3:
        classes = list(getattr(model, "classes_", []))
        k = classes.index(class_label) if class_label in classes else -1
        sv, base = sv[:, :, k], base[k]
    else:
        base = base[0]
    return np.asarray(sv, float), float(base)


def _phi(Y, W, mu0, mu1, pi):
    mu_w = np.where(W == 1, mu1, mu0)
    return mu1 - mu0 + (W - pi) / (pi * (1.0 - pi)) * (Y - mu_w)


def _fit_nuisance(m, e, X, Y, W, seed):
    return (
        m["fit"](X[W == 0], Y[W == 0], seed=seed),
        m["fit"](X[W == 1], Y[W == 1], seed=seed + 1),
        e["fit"](X, W, seed=seed + 2),
    )


def _predict_nuisance(m, e, fits, X, clip):
    mu0_fit, mu1_fit, pi_fit = fits
    pi = np.clip(np.asarray(e["predict"](pi_fit, X), float).ravel(), clip, 1 - clip)
    return m["predict"](mu0_fit, X), m["predict"](mu1_fit, X), pi


def ood_shap_wrapper(
    df1,
    df2,
    model_registry=None,
    model_m="rf_regressor",
    model_e="rf_classifier",
    model_tau="rf_regressor",
    feature_names=None,
    test_size=0.5,
    n_explain=500,
    clip_e=0.01,
    seed=2026,
    explain_pi=True,
):
    df1 = np.asarray(df1, float)
    df2 = np.asarray(df2, float)
    X = np.vstack([df1[:, :-1], df2[:, :-1]])
    Y = np.concatenate([df1[:, -1], df2[:, -1]])
    W = np.concatenate([np.zeros(len(df1), int), np.ones(len(df2), int)])
    p = X.shape[1]
    names = list(feature_names) if feature_names is not None else [f"x{j}" for j in range(p)]

    reg = model_registry if model_registry is not None else default_registry()
    m, e, t = reg[model_m], reg[model_e], reg[model_tau]

    X_tr, X_te, Y_tr, Y_te, W_tr, W_te = train_test_split(
        X, Y, W, test_size=test_size, stratify=W, random_state=seed
    )

    fits = _fit_nuisance(m, e, X_tr, Y_tr, W_tr, seed)
    phi_tr = np.zeros(len(X_tr))
    folds = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed + 3)
    for k, (a, b) in enumerate(folds.split(X_tr, W_tr)):
        f = _fit_nuisance(m, e, X_tr[a], Y_tr[a], W_tr[a], seed + 10 * (k + 1))
        mu0, mu1, pi = _predict_nuisance(m, e, f, X_tr[b], clip_e)
        phi_tr[b] = _phi(Y_tr[b], W_tr[b], mu0, mu1, pi)
    tau_fit = t["fit"](X_tr, phi_tr, seed=seed + 7)

    mu0, mu1, pi = _predict_nuisance(m, e, fits, X_te, clip_e)
    phi_te = _phi(Y_te, W_te, mu0, mu1, pi)
    tau_te = np.asarray(t["predict"](tau_fit, X_te), float).ravel()
    po_risk = float(np.mean((phi_te - tau_te) ** 2))
    var_phi = float(np.var(phi_te))
    po_r2 = float(1.0 - po_risk / max(var_phi, 1e-12))

    rows = np.random.default_rng(seed).choice(len(X_te), size=min(n_explain, len(X_te)), replace=False)
    Xe = X_te[rows]
    sv, base = _tree_shap(_tree_model(tau_fit), Xe)
    tau_e = tau_te[rows]
    shap_vimp = np.mean(np.abs(sv), axis=0)
    total = shap_vimp.sum()
    direction = np.array([
        spearmanr(Xe[:, j], sv[:, j])[0] if np.std(Xe[:, j]) > 0 and np.std(sv[:, j]) > 0 else np.nan
        for j in range(p)
    ])

    out = {
        "feature_names": names,
        "status": "ok" if po_r2 > 0 else "noise",
        "po_r2": po_r2,
        "po_risk": po_risk,
        "var_phi": var_phi,
        "mean_shift": float(np.mean(phi_te)),
        "mean_shift_se": float(np.std(phi_te, ddof=1) / np.sqrt(len(phi_te))),
        "shap_vimp": shap_vimp,
        "shap_share": shap_vimp / total if total > 0 else np.zeros(p),
        "shap_direction": direction,
        "rank": np.argsort(-shap_vimp),
        "shap_values": sv,
        "shap_base_value": base,
        "tau_hat": tau_e,
        "X_explained": Xe,
        "additivity_err": float(np.max(np.abs(base + sv.sum(axis=1) - tau_e))),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
    }

    out["shap_pi_vimp"] = None
    if explain_pi:
        try:
            sv_pi, base_pi = _tree_shap(_tree_model(fits[2]), Xe)
            out["shap_pi_vimp"] = np.mean(np.abs(sv_pi), axis=0)
            out["shap_pi_values"] = sv_pi
            out["shap_pi_base_value"] = base_pi
        except Exception as exc:  # non-tree propensity model (e.g. logistic_classifier)
            out["shap_pi_note"] = f"pi not explained: {exc}"
    return out


def compact(res, top=5):
    """JSON-serialisable summary of the dict returned by ``ood_shap_wrapper``."""
    names = res["feature_names"]
    order = res["rank"][:top]
    row = {
        "status": res["status"],
        "po_r2": res["po_r2"],
        "mean_shift": res["mean_shift"],
        "mean_shift_se": res["mean_shift_se"],
        "top_features": [names[j] for j in order],
        "top_share": [float(res["shap_share"][j]) for j in order],
        "top_direction": [None if np.isnan(res["shap_direction"][j]) else float(res["shap_direction"][j]) for j in order],
    }
    if res.get("shap_pi_vimp") is not None:
        pi_order = np.argsort(-res["shap_pi_vimp"])[:top]
        row["top_features_pi"] = [names[j] for j in pi_order]
    return row

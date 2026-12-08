"""Doubly-robust PO / PO-risk with RandomForest outcome models."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _as_1d(x) -> np.ndarray:
    return np.asarray(x, dtype=float).ravel()


def _rf_reg(X, y, seed: int, ntree: int = 100) -> RandomForestRegressor:
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    return RandomForestRegressor(
        n_estimators=ntree,
        max_features=max(1, round(p / 3)),
        min_samples_leaf=max(1, int(round(np.sqrt(n) / 2))),
        n_jobs=1,
        random_state=seed,
    ).fit(X, _as_1d(y))


def _rf_clf(X, y, seed: int, ntree: int = 100) -> RandomForestClassifier:
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    return RandomForestClassifier(
        n_estimators=ntree,
        max_features="sqrt",
        min_samples_leaf=max(1, int(round(np.sqrt(n) / 2))),
        n_jobs=1,
        random_state=seed,
    ).fit(X, np.asarray(y).ravel())


def doubly_robust_pseudo_outcome(Y, A, m0, m1, e, clip: float = 0.01) -> np.ndarray:
    """Γ = m1 - m0 + A(Y-m1)/e - (1-A)(Y-m0)/(1-e)."""
    Y, A, m0, m1, e = map(_as_1d, (Y, A, m0, m1, e))
    e = np.clip(e, clip, 1.0 - clip)
    return m1 - m0 + A * (Y - m1) / e - (1.0 - A) * (Y - m0) / (1.0 - e)


def po_risk_mse(tau, Y, A, m0, m1, e, clip: float = 1e-3) -> float:
    gamma = doubly_robust_pseudo_outcome(Y, A, m0, m1, e, clip=clip)
    return float(np.mean((gamma - _as_1d(tau)) ** 2))


@dataclass
class PORiskResult:
    gamma: np.ndarray
    tau_hat: np.ndarray
    e_hat: np.ndarray
    m0_hat: np.ndarray
    m1_hat: np.ndarray
    po_risk: np.ndarray
    overlap: float
    mode: str


def cross_fit_po_risk(
    X,
    Y,
    A,
    *,
    n_folds: int = 3,
    seed: int = 2026,
    ntree: int = 100,
    clip: float = 0.01,
    mode: str = "gain",
    propensity: str = "logistic",
    model_registry: Optional[Dict[str, Any]] = None,
) -> PORiskResult:
    """Cross-fit e, m0, m1 (RF outcome by default), then Γ_i and sortable PO-risk.

    mode='gain'  -> PO-risk_i = Γ̂_i (higher = more valuable to act on)
    mode='risk'  -> PO-risk_i = |Γ̂_i| (absolute action effect / risk mass)
    """
    X = np.asarray(X, dtype=float)
    Y = _as_1d(Y)
    A = _as_1d(A).astype(int)
    n = len(Y)
    if len(np.unique(A)) < 2:
        raise ValueError("A must contain both 0 and 1 for propensity overlap")

    gamma = np.zeros(n)
    e_hat = np.zeros(n)
    m0_hat = np.zeros(n)
    m1_hat = np.zeros(n)

    def fit_reg(x, y, z, s):
        if model_registry is not None:
            spec = model_registry["rf_regressor"]
            return np.asarray(spec["predict"](spec["fit"](x, y, seed=s), z)).ravel()
        return _rf_reg(x, y, s, ntree).predict(z)

    def fit_prop(x, a, z, s):
        if model_registry is not None and propensity == "rf":
            spec = model_registry["rf_classifier"]
            return np.asarray(spec["predict"](spec["fit"](x, a, seed=s), z)).ravel()
        if propensity == "rf":
            return _rf_clf(x, a, s, ntree).predict_proba(z)[:, 1]
        pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=300, random_state=s),
        )
        return pipe.fit(x, a).predict_proba(z)[:, 1]

    folds = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    for fold, (tr, te) in enumerate(folds.split(X, A)):
        a0, a1 = tr[A[tr] == 0], tr[A[tr] == 1]
        if len(a0) < 5 or len(a1) < 5:
            continue
        m0 = fit_reg(X[a0], Y[a0], X[te], seed + fold)
        m1 = fit_reg(X[a1], Y[a1], X[te], seed + fold + 17)
        e = fit_prop(X[tr], A[tr], X[te], seed + fold + 33)
        e = np.clip(e, clip, 1.0 - clip)
        m0_hat[te], m1_hat[te], e_hat[te] = m0, m1, e
        gamma[te] = doubly_robust_pseudo_outcome(Y[te], A[te], m0, m1, e, clip=clip)

    # Second-stage RF tau(X) on pooled cross-fitted Γ
    if model_registry is not None:
        spec = model_registry["rf_regressor"]
        tau_fit = spec["fit"](X, gamma, seed=seed + 100)
        tau_hat = np.asarray(spec["predict"](tau_fit, X)).ravel()
    else:
        tau_hat = _rf_reg(X, gamma, seed + 100, ntree).predict(X)

    if mode == "gain":
        po_risk = tau_hat.copy()
    elif mode == "risk":
        po_risk = np.abs(tau_hat)
    else:
        raise ValueError("mode must be 'gain' or 'risk'")

    overlap = float(np.mean((e_hat >= 0.05) & (e_hat <= 0.95)))
    return PORiskResult(
        gamma=gamma,
        tau_hat=tau_hat,
        e_hat=e_hat,
        m0_hat=m0_hat,
        m1_hat=m1_hat,
        po_risk=po_risk,
        overlap=overlap,
        mode=mode,
    )


def shuffled_po_negative_control(po_risk: np.ndarray, seed: int = 0) -> np.ndarray:
    """Break X–PO association while keeping the marginal score distribution."""
    rng = np.random.default_rng(seed)
    return rng.permutation(np.asarray(po_risk, dtype=float))

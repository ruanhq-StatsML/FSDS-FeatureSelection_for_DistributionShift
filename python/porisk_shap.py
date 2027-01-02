"""SHAP monitoring of the PO-risk pseudo-outcome regression.

The PO-risk pipeline regresses the doubly-robust pseudo-outcome phi(Z) on X
with a random forest, tau_hat(X) ~ E[phi | X].  tau_hat(x) is the per-sample
OOD (shift) score.  This module explains and audits that regression:

* TreeSHAP of tau_hat      -> which features drive each sample's OOD score,
                              and globally (mean |SHAP|).
* TreeSHAP of pi_hat       -> the same for the covariate-shift (domain
                              classifier) score used by the density ratio.
* Label-permutation null   -> refit tau on permuted pseudo-outcomes, take the
                              SHAP importances of that null model; a feature
                              is only reported when it beats the largest null
                              importance over all features and permutations
                              (family-wise error 1/(n_null+1)).
* Health flags             -> PO R^2 (does tau beat a constant at all),
                              exact additivity of the SHAP decomposition,
                              rank stability across two forests, agreement
                              with PermuCATE, drift vs a previous checkpoint.

``mean_shift`` (+- ``mean_shift_se``) is the DR estimate of the average shift
E[tau(X)].  SHAP explains how tau_hat varies around that average, so a uniform
shift gives status ``noise`` with a clearly non-zero ``mean_shift``.

``status`` summarises the above:
    ok     PO R^2 > 0, the regression carries signal
    weak   PO R^2 <= 0 but some features clear the null (partial signal)
    noise  PO R^2 <= 0 and nothing clears the null: tau_hat is fit to noise,
           SHAP values describe the noise and must not be used for selection
"""
from __future__ import annotations

import numpy as np
import shap
from scipy.stats import spearmanr

from fsds_porisk_rf import (
    RFConfig,
    _proba_pos,
    _split,
    dr_pseudo_outcome,
    fit_porisk_nuisance,
    rf_regressor,
)


def _tree_shap(model, X, class_label=None):
    """TreeSHAP values (n, p) and base value; for a classifier, class `class_label`."""
    ex = shap.TreeExplainer(model)
    sv = ex.shap_values(X, check_additivity=False)
    base = np.atleast_1d(ex.expected_value)
    if class_label is not None:
        k = list(model.classes_).index(class_label)
        sv = sv[k] if isinstance(sv, list) else sv[:, :, k]
        base = base[k] if base.size > 1 else base[0]
    else:
        base = base[0]
        if isinstance(sv, list):
            sv = sv[0]
    return np.asarray(sv, float), float(base)


def _share(g):
    s = float(np.sum(g))
    return g / s if s > 0 else np.zeros_like(g)


def _rank_corr(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(spearmanr(a, b)[0])


def _topk_overlap(a, b, k):
    return len(set(np.argsort(-a)[:k]) & set(np.argsort(-b)[:k])) / k


def explain_po_regression(
    X,
    Y,
    W,
    names=None,
    seed=2026,
    clip=1e-2,
    cfg: RFConfig = RFConfig(),
    test_size=0.5,
    n_explain=400,
    n_null=19,
    top_k=8,
    vimp=None,
    prev=None,
    explain_pi=True,
):
    """Fit the RF PO-risk nuisances on a train split and audit tau_hat with SHAP.

    vimp : optional PermuCATE / LOCO importances on the same features, used
           only to report agreement with the SHAP ranking.
    prev : the dict returned by an earlier call; adds drift-vs-previous fields.
    """
    X = np.asarray(X, float)
    Y = np.asarray(Y, float).ravel()
    W = np.asarray(W, int).ravel()
    n, p = X.shape
    names = list(names) if names is not None else [f"x{j}" for j in range(p)]
    top_k = min(top_k, p)
    rng = np.random.default_rng(seed)

    X_tr, X_te, Y_tr, Y_te, W_tr, W_te = _split(X, Y, W, test_size, seed)
    nuis = fit_porisk_nuisance(X_tr, Y_tr, W_tr, seed=seed, clip=clip, cfg=cfg)
    mu0_tr, mu1_tr, pi_tr = nuis.predict(X_tr)
    phi_tr = dr_pseudo_outcome(Y_tr, W_tr, mu0_tr, mu1_tr, pi_tr, clip)
    mu0, mu1, pi = nuis.predict(X_te)
    phi = dr_pseudo_outcome(Y_te, W_te, mu0, mu1, pi, clip)
    tau_te = nuis.tau.predict(X_te)
    po_risk = float(np.mean((phi - tau_te) ** 2))
    var_phi = float(np.var(phi))
    po_r2 = float(1.0 - po_risk / max(var_phi, 1e-12))
    mean_shift = float(np.mean(phi))
    mean_shift_se = float(np.std(phi, ddof=1) / np.sqrt(len(phi)))

    rows = rng.choice(len(X_te), size=min(n_explain, len(X_te)), replace=False)
    Xe = X_te[rows]
    sv, base = _tree_shap(nuis.tau, Xe)
    tau_e = tau_te[rows]
    additivity_err = float(np.max(np.abs(base + sv.sum(axis=1) - tau_e)))
    g = np.mean(np.abs(sv), axis=0)
    share = _share(g)
    direction = np.array([_rank_corr(Xe[:, j], sv[:, j]) for j in range(p)])

    null = np.zeros((n_null, p))
    for b in range(n_null):
        tau_b = rf_regressor(len(X_tr), p, seed + 500 + b, cfg).fit(X_tr, rng.permutation(phi_tr))
        null[b] = np.mean(np.abs(_tree_shap(tau_b, Xe)[0]), axis=0)
    null_mean, null_sd = null.mean(axis=0), null.std(axis=0, ddof=1) if n_null > 1 else np.zeros(p)
    z = (g - null_mean) / (null_sd + 1e-12)
    # family-wise rule: a feature must beat the largest null importance over all
    # features and all permutations (exact FWER 1/(n_null+1) under exchangeability)
    null_max = float(null.max())
    significant = g > null_max

    tau_b = rf_regressor(len(X_tr), p, seed + 900, cfg).fit(X_tr, phi_tr)
    g_alt = np.mean(np.abs(_tree_shap(tau_b, Xe)[0]), axis=0)
    stability = _rank_corr(g, g_alt)

    if po_r2 > 0:
        status = "ok"
    elif significant.any():
        status = "weak"
    else:
        status = "noise"

    res = {
        "names": names,
        "status": status,
        "po_risk": po_risk,
        "var_phi": var_phi,
        "po_r2": po_r2,
        "mean_shift": mean_shift,
        "mean_shift_se": mean_shift_se,
        "rho": float(np.clip(po_r2, 0.0, 1.0)),
        "rows": rows,
        "shap_tau": sv,
        "base_value": base,
        "tau_hat": tau_e,
        "X_explained": Xe,
        "importance": g,
        "share": share,
        "direction": direction,
        "null_importance": null_mean,
        "null_sd": null_sd,
        "null_threshold": null_max,
        "z": z,
        "significant": significant,
        "rank": np.argsort(-g),
        "additivity_err": additivity_err,
        "rank_stability": stability,
        "top_k_mass": float(np.sort(share)[::-1][:top_k].sum()),
        "signal_ratio": float(g.sum() / max(null_mean.sum(), 1e-12)),
    }

    if explain_pi:
        sv_pi, base_pi = _tree_shap(nuis.pi, Xe, class_label=1)
        g_pi = np.mean(np.abs(sv_pi), axis=0)
        res.update(
            shap_pi=sv_pi,
            base_value_pi=base_pi,
            pi_hat=_proba_pos(nuis.pi, Xe),
            importance_pi=g_pi,
            share_pi=_share(g_pi),
            tau_pi_rank_corr=_rank_corr(g, g_pi),
            tau_pi_top_k_overlap=_topk_overlap(g, g_pi, top_k),
        )

    if vimp is not None:
        vimp = np.asarray(vimp, float)
        res["permucate_rank_corr"] = _rank_corr(g, vimp)
        res["permucate_top_k_overlap"] = _topk_overlap(g, vimp, top_k)

    if prev is not None and "share" in prev:
        res["drift_l1"] = float(np.abs(share - prev["share"]).sum())
        res["drift_rank_corr"] = _rank_corr(g, prev["importance"])
    return res


def summary_row(res, top_k=5):
    """Flat JSON-serialisable summary of an ``explain_po_regression`` result."""
    names = res["names"]
    row = {
        "status": res["status"],
        "po_r2": res["po_r2"],
        "mean_shift": res["mean_shift"],
        "mean_shift_se": res["mean_shift_se"],
        "rho": res["rho"],
        "additivity_err": res["additivity_err"],
        "rank_stability": res["rank_stability"],
        "top_k_mass": res["top_k_mass"],
        "signal_ratio": res["signal_ratio"],
        "n_significant": int(res["significant"].sum()),
        "top": [names[j] for j in res["rank"][:top_k]],
        "top_share": [float(res["share"][j]) for j in res["rank"][:top_k]],
        "significant": [names[j] for j in res["rank"] if res["significant"][j]],
    }
    for k in ("tau_pi_rank_corr", "tau_pi_top_k_overlap", "permucate_rank_corr",
              "permucate_top_k_overlap", "drift_l1", "drift_rank_corr"):
        if k in res:
            row[k] = float(res[k])
    return row


def explain_sample(res, i, top=5):
    """Why sample ``i`` (index into the explained rows) gets its OOD score."""
    names = res["names"]
    sv = res["shap_tau"][i]
    order = np.argsort(-np.abs(sv))[:top]
    return {
        "tau_hat": float(res["tau_hat"][i]),
        "base_value": res["base_value"],
        "contributions": [
            (names[j], float(res["X_explained"][i, j]), float(sv[j])) for j in order
        ],
    }


def to_table(res):
    import pandas as pd

    cols = {
        "feature": res["names"],
        "shap_importance": res["importance"],
        "share": res["share"],
        "null_importance": res["null_importance"],
        "z_vs_null": res["z"],
        "significant": res["significant"],
        "direction": res["direction"],
    }
    if "importance_pi" in res:
        cols["shap_importance_pi"] = res["importance_pi"]
    return pd.DataFrame(cols).sort_values("shap_importance", ascending=False).reset_index(drop=True)


def plot_monitor(res, path, top=12):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = res["rank"][:top]
    names = [res["names"][j] for j in order]
    fig, ax = plt.subplots(1, 2, figsize=(11, 0.45 * top + 1.8))
    y = np.arange(len(order))[::-1]
    ax[0].barh(y, res["importance"][order], color="C0", label="tau_hat")
    ax[0].errorbar(res["null_importance"][order], y, xerr=res["null_sd"][order], fmt="k.", label="label-permutation null")
    ax[0].set_yticks(y)
    ax[0].set_yticklabels(names)
    ax[0].set_xlabel("mean |SHAP| of the OOD score tau_hat")
    ax[0].set_title(f"status={res['status']}  PO-R2={res['po_r2']:.3f}")
    ax[0].legend(loc="lower right", fontsize=8)
    sv, Xe = res["shap_tau"][:, order], res["X_explained"][:, order]
    for k in range(len(order)):
        v = Xe[:, k]
        c = (v - v.min()) / (np.ptp(v) + 1e-12)
        ax[1].scatter(sv[:, k], np.full(len(v), y[k]) + np.random.default_rng(k).uniform(-0.25, 0.25, len(v)),
                      c=c, cmap="coolwarm", s=5)
    ax[1].set_yticks(y)
    ax[1].set_yticklabels(names)
    ax[1].axvline(0, color="grey", lw=0.5)
    ax[1].set_xlabel("SHAP value (colour = feature value)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)

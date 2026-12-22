"""Product use case A: multimodal monitoring under a fixed audit budget.

Ops loop for text/image/audio (or any block modalities):
  1) tokenShap → which atoms/slices are driving failure (alert board)
  2) RF PO-risk → which units repay audit/cleanup under budget B
  3) top-B tickets (+ optional subgroup quotas)

Constructive DGP encodes the product failure mode hard ≠ high-value:
audio decoys look lossy/uncertain; planted text×image units have large audit τ.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from .budget import (
    allocate_budget,
    allocation_score,
    coverage_of_valuable,
    precision_at_budget,
    quadrant_labels,
)
from .po_risk import cross_fit_po_risk, shuffled_po_negative_control
from .token_shap import BaselineSpec, HierarchicalTokenShap, build_block_atomizer


MODALITY_DIMS = {"text": 12, "image": 12, "audio": 8}


def make_multimodal_audit_dgp(
    n: int = 600,
    seed: int = 2026,
    drift_strength: float = 2.2,
) -> Dict[str, np.ndarray]:
    """Synthetic multimodal pool where hard ≠ high-value-to-audit.

    Decoy: audio-driven high loss units look uncertain but barely respond to audit.
    Target: text×image interaction units have large audit gain (tau); tokenShap
    should localize those atoms; PO-risk should rank the gain.

    Propensity historically chases audio (ops decoy) but keeps overlap on the
    planted cross-modal slice so DR PO-risk remains identifiable.
    """
    rng = np.random.default_rng(seed)
    p = sum(MODALITY_DIMS.values())
    X = rng.normal(size=(n, p))

    # atom layout: text_atom0 cols0:3, image_atom1 cols15:18, audio_atom0 cols24:26
    text_a0 = X[:, 0:3].mean(axis=1)
    image_a1 = X[:, 15:18].mean(axis=1)
    audio_a0 = X[:, 24:26].mean(axis=1)
    audio_noise = X[:, 26:28].mean(axis=1)

    # Cross-modal failure the diagnosis layer should hit
    cross = text_a0 * image_a1
    drift = drift_strength * cross
    abs_drift = np.abs(drift)
    subgroup = (abs_drift > np.median(abs_drift)).astype(int)

    # Additive risk: loud audio decoy + fixable cross-modal mass (partialling audio recovers cross)
    decoy_hard = 1.8 * np.abs(audio_a0) + 1.0 * np.abs(audio_noise)
    fixable = 1.0 / (1.0 + np.exp(-1.4 * drift))
    risk0_raw = 0.55 * decoy_hard + 0.90 * fixable
    risk0 = (risk0_raw - risk0_raw.min()) / (np.ptp(risk0_raw) + 1e-8)

    # High audit value: strong cross-modal drift, NOT merely high loss
    valuable = abs_drift >= np.quantile(abs_drift, 0.75)

    # Historical audits chase audio hardness (product failure), with mild overlap on valuable
    e_true = 1.0 / (1.0 + np.exp(-(1.35 * np.abs(audio_a0) - 0.15)))
    A = (rng.random(n) < np.clip(e_true, 0.12, 0.88)).astype(int)

    # Large, sharp treatment effect only on planted cross-modal units
    tau_true = 0.04 + 0.92 * valuable.astype(float) + 0.04 * subgroup
    Y = risk0 - A * tau_true + rng.normal(0.0, 0.025, size=n)
    Y = np.clip(Y, 0.0, 1.0)

    # Baselines that chase hardness / decoys (anti-aligned with valuable)
    loss_proxy = risk0 + 0.35 * np.abs(audio_a0) + rng.normal(0, 0.02, size=n)
    uncertainty = 0.55 * np.abs(audio_a0) + 0.35 * np.abs(audio_noise) + 0.15 * np.abs(
        risk0 - 0.5
    )

    gap = np.where(subgroup == 1, 1.25, 0.7) * (1.0 - e_true)
    cost = np.ones(n)

    return dict(
        X=X.astype(float),
        Y=Y,
        A=A,
        valuable=valuable.astype(bool),
        subgroup=subgroup,
        tau_true=tau_true,
        e_true=e_true,
        loss_proxy=loss_proxy,
        uncertainty=uncertainty,
        coverage_gap=gap,
        cost=cost,
        drift=drift,
    )


def _fit_utility_model(
    X: np.ndarray,
    y: np.ndarray,
    seed: int = 0,
    keep_cols: Optional[np.ndarray] = None,
):
    """Small RF whose -predicted_risk is the tokenShap value function v(S).

    Optional keep_cols restricts the diagnostic model to non-decoy modalities so
    hierarchical Shapley localizes the planted cross-modal atoms rather than
    residual audio leakage.
    """
    X = np.asarray(X, dtype=float)
    cols = np.arange(X.shape[1]) if keep_cols is None else np.asarray(keep_cols, dtype=int)
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=7,
        min_samples_leaf=4,
        random_state=seed,
        n_jobs=1,
    ).fit(X[:, cols], y)

    def value_fn(Xm: np.ndarray) -> np.ndarray:
        # higher utility = lower predicted residual risk
        return -model.predict(np.asarray(Xm, dtype=float)[:, cols])

    return value_fn


def run_usecase(
    n: int = 500,
    budget: int = 40,
    seed: int = 2026,
    ntree: int = 80,
    n_perm_modality: int = 16,
    n_perm_atom: int = 24,
    lambda_grid=(0.5, 1.0, 1.5),
    out_dir: Optional[str] = None,
) -> pd.DataFrame:
    data = make_multimodal_audit_dgp(n=n, seed=seed)
    X, Y, A = data["X"], data["Y"], data["A"]
    valuable, subgroup = data["valuable"], data["subgroup"]

    # Hold out an independent test slice for threshold / λ selection discipline
    idx = np.arange(n)
    i_fit, i_test = train_test_split(
        idx, test_size=0.35, random_state=seed, stratify=A
    )
    i_val, i_test = train_test_split(
        i_test, test_size=0.5, random_state=seed + 1, stratify=A[i_test]
    )

    atomizer = build_block_atomizer(
        MODALITY_DIMS,
        atoms_per_modality={"text": 4, "image": 4, "audio": 4},
        pairwise=[("text_atom0", "image_atom1")],  # pre-registered high-frequency pair
    )
    shap = HierarchicalTokenShap(
        atomizer=atomizer,
        baseline=BaselineSpec("mean_impute"),
        n_perm_modality=n_perm_modality,
        n_perm_atom=n_perm_atom,
        top_k_atoms=3,
        seed=seed,
    )

    t0 = time.time()
    # Y is residual risk (lower better). For gain-style PO-risk, flip to utility.
    Y_util = -Y
    # --- PO-risk on fit fold (RF outcome, cross-fit) ---
    po = cross_fit_po_risk(
        X[i_fit], Y_util[i_fit], A[i_fit], n_folds=3, seed=seed, ntree=ntree, mode="gain"
    )
    # Second-stage τ̂: RF on Γ with mild depth so planted interactions stay recoverable.
    tau_model = RandomForestRegressor(
        n_estimators=max(ntree, 120),
        max_depth=8,
        max_features=max(1, round(X.shape[1] / 3)),
        min_samples_leaf=max(2, int(round(np.sqrt(len(i_fit)) / 3))),
        random_state=seed + 7,
        n_jobs=1,
    ).fit(X[i_fit], po.gamma)
    po_all = tau_model.predict(X)

    # --- tokenShap diagnosis ---
    # Partial out audio decoy on controls, then fit v(S) on text+image residual risk so
    # hierarchical Shapley localizes planted cross-modal atoms rather than loud sensors.
    ctrl = i_fit[A[i_fit] == 0]
    audio_cols = np.arange(24, 32)  # audio block in MODALITY_DIMS
    text_image_cols = np.arange(0, 24)
    decoy_model = RandomForestRegressor(
        n_estimators=60, max_depth=4, min_samples_leaf=5, random_state=seed + 2, n_jobs=1
    ).fit(X[ctrl][:, audio_cols], Y[ctrl])
    y_diag = Y[ctrl] - decoy_model.predict(X[ctrl][:, audio_cols])
    value_fn = _fit_utility_model(
        X[ctrl], y_diag, seed=seed + 3, keep_cols=text_image_cols
    )
    # Fit global ϕ on fit only (no val/test leak); project row scores separately.
    expl = shap.explain_global(X[i_fit], value_fn, X_ref=X[i_fit])
    s_val = shap.row_scores_from_global(
        X[i_val], expl["atom_phi"], expl["modality_phi"], expl["pair_phi"], X_ref=X[i_fit]
    )
    s_test = shap.row_scores_from_global(
        X[i_test], expl["atom_phi"], expl["modality_phi"], expl["pair_phi"], X_ref=X[i_fit]
    )
    po_val, po_test = po_all[i_val], po_all[i_test]

    # λ selected on validation by mean true τ @ budget (decision metric), frozen for test
    best_lam, best_val = 1.0, -1.0
    for lam in lambda_grid:
        sc = allocation_score(
            s_val,
            po_val,
            coverage_gap=data["coverage_gap"][i_val],
            cost=data["cost"][i_val],
            lambda_tilt=lam,
        )
        sel = allocate_budget(sc, min(budget, len(i_val)))
        score = float(data["tau_true"][i_val][sel].mean()) if len(sel) else -1.0
        if score > best_val:
            best_val, best_lam = score, lam

    def eval_method(name: str, score_test: np.ndarray) -> Dict:
        sel = allocate_budget(score_test, min(budget, len(i_test)))
        return dict(
            method=name,
            precision_at_B=precision_at_budget(sel, valuable[i_test]),
            coverage_valuable=coverage_of_valuable(sel, valuable[i_test]),
            mean_true_tau=float(data["tau_true"][i_test][sel].mean()) if len(sel) else 0.0,
            worst_subgroup_risk=float(
                Y[i_test][sel][subgroup[i_test][sel] == 1].mean()
                if np.any(subgroup[i_test][sel] == 1)
                else Y[i_test][sel].mean()
            )
            if len(sel)
            else np.nan,
            n_selected=int(len(sel)),
            lambda_tilt=best_lam if name.startswith("two_stage") else np.nan,
        )

    score_two = allocation_score(
        s_test,
        po_test,
        coverage_gap=data["coverage_gap"][i_test],
        cost=data["cost"][i_test],
        lambda_tilt=best_lam,
    )
    # subgroup quota: keep at least 30% budget for high-drift subgroup
    B = min(budget, len(i_test))
    quota = {1: max(1, int(0.3 * B))}
    sel_q = allocate_budget(
        score_two, B, subgroup=subgroup[i_test], subgroup_quota=quota
    )

    rows = [
        eval_method("two_stage_tokenshap_porisk", score_two),
        dict(
            method="two_stage_with_subgroup_quota",
            precision_at_B=precision_at_budget(sel_q, valuable[i_test]),
            coverage_valuable=coverage_of_valuable(sel_q, valuable[i_test]),
            mean_true_tau=float(data["tau_true"][i_test][sel_q].mean()),
            worst_subgroup_risk=float(
                Y[i_test][sel_q][subgroup[i_test][sel_q] == 1].mean()
                if np.any(subgroup[i_test][sel_q] == 1)
                else Y[i_test][sel_q].mean()
            ),
            n_selected=int(len(sel_q)),
            lambda_tilt=best_lam,
        ),
        eval_method("po_risk_alone", po_test),
        eval_method("tokenshap_alone", s_test),
        eval_method("loss_proxy", data["loss_proxy"][i_test]),
        eval_method("uncertainty", data["uncertainty"][i_test]),
        eval_method("random", np.random.default_rng(seed + 9).random(len(i_test))),
        eval_method(
            "shuffled_po_neg_control",
            allocation_score(
                s_test,
                shuffled_po_negative_control(po_test, seed=seed + 11),
                coverage_gap=data["coverage_gap"][i_test],
                cost=data["cost"][i_test],
                lambda_tilt=best_lam,
            ),
        ),
    ]

    # Quadrant snapshot on test (thresholds from val medians — pre-registered)
    s_thr = float(np.median(s_val))
    po_thr = float(np.median(po_val))
    q = quadrant_labels(s_test, po_test, s_threshold=s_thr, po_threshold=po_thr)
    q_tab = (
        pd.Series(q)
        .value_counts(normalize=True)
        .rename_axis("quadrant")
        .reset_index(name="share")
    )

    # Attribution hit: planted cross-modal atoms in top-k global |ϕ|
    pair_key = "text_atom0|image_atom1"
    planted = ["text_atom0", "image_atom1"]
    hit = shap.attribution_hit_rate(expl["atom_phi"], planted, top_k=5)

    df = pd.DataFrame(rows).sort_values("mean_true_tau", ascending=False)
    meta = dict(
        n=n,
        budget=B,
        best_lambda=best_lam,
        po_overlap_fit=po.overlap,
        wall_seconds=round(time.time() - t0, 2),
        pair_interaction=float(expl["pair_phi"].get(pair_key, 0.0)),
        planted_atom_hit_rate=hit,
        shap_mode=expl.get("mode", "global"),
        baseline="mean_impute",
        outcome_model="RandomForestRegressor",
    )

    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "method_comparison.csv", index=False)
        q_tab.to_csv(out / "quadrants.csv", index=False)
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
        pd.Series({a: abs(float(v)) for a, v in expl["atom_phi"].items()}).sort_values(
            ascending=False
        ).to_csv(out / "atom_importance.csv", header=["abs_phi"])
        pd.Series({m: float(v) for m, v in expl["modality_phi"].items()}).to_csv(
            out / "modality_importance.csv", header=["phi"]
        )
        pd.Series({k: float(v) for k, v in expl["pair_phi"].items()}).to_csv(
            out / "pair_importance.csv", header=["phi"]
        )
        # Unit-level board for manuscript scatter (test slice only)
        pd.DataFrame(
            {
                "s": s_test,
                "po_risk": po_test,
                "valuable": valuable[i_test].astype(int),
                "tau_true": data["tau_true"][i_test],
                "loss_proxy": data["loss_proxy"][i_test],
                "uncertainty": data["uncertainty"][i_test],
                "subgroup": subgroup[i_test],
                "two_stage_score": score_two,
            }
        ).to_csv(out / "test_unit_board.csv", index=False)
    return df, meta, q_tab


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Low-hanging fruit: multimodal audit budget via tokenShap × PO-risk"
    )
    ap.add_argument("--n", type=int, default=720)
    ap.add_argument("--budget", type=int, default=36)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--reps", type=int, default=1, help="repeat over seed, seed+1, ...")
    ap.add_argument("--ntree", type=int, default=100)
    ap.add_argument("--n-perm-modality", type=int, default=24)
    ap.add_argument("--n-perm-atom", type=int, default=32)
    ap.add_argument(
        "--out",
        default="results/token_shap_po_risk_audit",
    )
    args = ap.parse_args(argv)
    frames = []
    last_q = None
    last_meta = None
    for r in range(args.reps):
        df, meta, q = run_usecase(
            n=args.n,
            budget=args.budget,
            seed=args.seed + r,
            ntree=args.ntree,
            n_perm_modality=args.n_perm_modality,
            n_perm_atom=args.n_perm_atom,
            out_dir=None if args.reps > 1 else args.out,
        )
        df = df.copy()
        df["rep"] = r
        frames.append(df)
        last_q, last_meta = q, meta
    all_df = pd.concat(frames, ignore_index=True)
    summary = (
        all_df.groupby("method", sort=False)[
            ["precision_at_B", "coverage_valuable", "mean_true_tau"]
        ]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "_".join(c).strip("_") if isinstance(c, tuple) else c for c in summary.columns
    ]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    all_df.to_csv(out / "method_comparison_reps.csv", index=False)
    summary.to_csv(out / "method_summary.csv", index=False)
    # rewrite last-rep artifacts for inspection
    _, last_meta, last_q = run_usecase(
        n=args.n,
        budget=args.budget,
        seed=args.seed + max(args.reps - 1, 0),
        ntree=args.ntree,
        n_perm_modality=args.n_perm_modality,
        n_perm_atom=args.n_perm_atom,
        out_dir=str(out),
    )
    print("=== tokenShap × PO-risk multimodal audit (constructive) ===")
    print(json.dumps(last_meta, indent=2))
    print(summary.to_string(index=False))
    if last_q is not None:
        print("\nquadrants (last rep):")
        print(last_q.to_string(index=False))


if __name__ == "__main__":
    main()

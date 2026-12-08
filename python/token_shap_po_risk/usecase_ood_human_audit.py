"""Use case aligned with ``python/ood_eval/ood_audit.tex``.

Document claim (OOD-regularized human auditing):
  estimate pool mean human score μ under audit budget B via IPW-PPI, with
  inclusion probs π_i ∝ residual-sd × (1 + λ · OOD-rank), mixed with uniform.

This script keeps that estimator, and adds the tokenShap × PO-risk decision layer:
  - tokenShap localizes which feature atoms drive the proxy residual / OOD mass;
  - RF cross-fitted PO-risk ranks units by historical audit treatment gain on |Y-f|;
  - two-stage score feeds either top-B selection or OOD-style π_i weights.

Synthetic shift: judge is noisier on a planted feature-block subgroup (the OOD tail).
Hard decoy metadata inflate residual-sd without being the true shift coordinates.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from ood_eval.ood_audit import estimate, inclusion_probs, ood_rank  # noqa: E402

from token_shap_po_risk.budget import (  # noqa: E402
    allocate_budget,
    allocation_score,
    coverage_of_valuable,
    precision_at_budget,
)
from token_shap_po_risk.po_risk import (  # noqa: E402
    cross_fit_po_risk,
    shuffled_po_negative_control,
)
from token_shap_po_risk.token_shap import (  # noqa: E402
    BaselineSpec,
    HierarchicalTokenShap,
    build_block_atomizer,
)


FEATURE_BLOCKS = {"prompt": 8, "response": 8, "meta": 6}


def make_ood_judge_dgp(
    n_hist: int = 400,
    n_pool: int = 500,
    seed: int = 2026,
) -> Dict[str, np.ndarray]:
    """History + shifted pool. Shift lives in prompt_atom0 × response_atom1."""
    rng = np.random.default_rng(seed)
    p = sum(FEATURE_BLOCKS.values())

    def draw(n, shift=False):
        X = rng.normal(size=(n, p))
        if shift:
            # push mass into the planted cross-block interaction region
            X[:, 0:2] += 1.1
            X[:, 10:12] -= 0.9
        prompt0 = X[:, 0:2].mean(1)
        resp1 = X[:, 10:12].mean(1)
        decoy = np.abs(X[:, 16:18].mean(1))  # meta decoy
        # true human preference
        logit = 0.9 * prompt0 + 0.6 * resp1 - 0.2 * decoy
        y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)
        # judge: accurate on history-like, noisy on planted interaction / shift
        interaction = prompt0 * resp1
        noise = 0.15 + 0.85 * (np.abs(interaction) > np.median(np.abs(interaction)))
        if shift:
            noise = np.clip(noise + 0.35, 0, 1)
        f = np.clip(y + rng.normal(0, noise, size=n) * 0.55, 0, 1)
        residual = np.abs(y - f)
        valuable = residual >= np.quantile(residual, 0.75)
        return dict(
            X=X,
            y=y,
            f=f,
            residual=residual,
            valuable=valuable.astype(bool),
            interaction=interaction,
            decoy=decoy,
        )

    hist = draw(n_hist, shift=False)
    pool = draw(n_pool, shift=True)

    # Historical audits A: more likely when meta decoy is loud (biased toward useless audits)
    e = 1 / (1 + np.exp(-(1.2 * hist["decoy"] - 0.5 * np.abs(hist["interaction"]))))
    A = (rng.random(n_hist) < np.clip(e, 0.1, 0.9)).astype(int)
    # Outcome: post-audit residual (human label resolves disagreement) — gain = residual drop
    tau = 0.05 + 0.75 * hist["valuable"].astype(float)
    Y = hist["residual"] - A * tau + rng.normal(0, 0.03, n_hist)
    Y = np.clip(Y, 0, 1)
    hist.update(A=A, Y=Y, tau_true=tau, e_true=e)
    return dict(hist=hist, pool=pool)


def _value_fn_from_residual_model(X, residual, seed=0):
    m = RandomForestRegressor(
        n_estimators=60, max_depth=5, min_samples_leaf=5, random_state=seed, n_jobs=1
    ).fit(X, residual)

    def value_fn(Xm):
        return -m.predict(np.asarray(Xm, float))

    return value_fn


def run_usecase(
    n_hist: int = 400,
    n_pool: int = 500,
    budget: int = 50,
    seed: int = 2026,
    ntree: int = 60,
    ood_lam: float = 1.0,
    alpha: float = 0.5,
    out_dir: Optional[str] = None,
):
    t0 = time.time()
    data = make_ood_judge_dgp(n_hist=n_hist, n_pool=n_pool, seed=seed)
    H, P = data["hist"], data["pool"]

    # --- document baseline: OOD-tilted residual-sd plan ---
    # residual-sd proxy from history squared residual
    rf_sd = RandomForestRegressor(
        n_estimators=ntree, min_samples_leaf=8, random_state=seed, n_jobs=1
    ).fit(H["X"], (H["y"] - H["f"]) ** 2)
    v_pool = np.sqrt(np.clip(rf_sd.predict(P["X"]), 0, None) + 1e-3)
    rk, _ = ood_rank(H["X"], P["X"], seed=seed)
    pi_ood = inclusion_probs(v_pool, rk, budget, lam=ood_lam, alpha=alpha)

    # --- PO-risk on history (RF outcome on utility = -residual risk) ---
    po = cross_fit_po_risk(
        H["X"], -H["Y"], H["A"], n_folds=3, seed=seed, ntree=ntree, mode="gain"
    )
    tau_model = RandomForestRegressor(
        n_estimators=ntree,
        max_features=max(1, round(H["X"].shape[1] / 3)),
        min_samples_leaf=max(1, int(round(np.sqrt(len(H["X"])) / 2))),
        random_state=seed + 3,
        n_jobs=1,
    ).fit(H["X"], po.gamma)
    po_pool = tau_model.predict(P["X"])

    # --- tokenShap global localization on history residual model ---
    atomizer = build_block_atomizer(
        FEATURE_BLOCKS,
        atoms_per_modality={"prompt": 4, "response": 4, "meta": 3},
        pairwise=[("prompt_atom0", "response_atom1")],
    )
    shap = HierarchicalTokenShap(
        atomizer,
        BaselineSpec("mean_impute"),
        n_perm_modality=16,
        n_perm_atom=20,
        top_k_atoms=3,
        seed=seed,
    )
    value_fn = _value_fn_from_residual_model(H["X"], H["residual"], seed=seed + 5)
    expl = shap.explain_global(P["X"], value_fn, X_ref=H["X"])
    s = expl["sample_s"]
    hit = shap.attribution_hit_rate(
        expl["atom_phi"], ["prompt_atom0", "response_atom1"], top_k=3
    )

    # coverage gap: under-audited OOD mass
    gap = rk.copy()
    cost = np.ones(n_pool)
    score_two = allocation_score(s, po_pool, coverage_gap=gap, cost=cost, lambda_tilt=1.0)

    # Inclusion probs from two-stage score (same mixture form as the tex)
    w_two = np.maximum(score_two, 0) + 1e-6
    # normalize like residual-sd channel
    pi_two = inclusion_probs(w_two, rk, budget, lam=ood_lam, alpha=alpha)
    pi_po = inclusion_probs(np.maximum(po_pool, 0) + 1e-6, np.zeros(n_pool), budget, lam=0.0, alpha=alpha)
    pi_uni = np.full(n_pool, budget / n_pool)

    def eval_pi(name: str, pi: np.ndarray) -> Dict:
        plan_df = pd.DataFrame(
            dict(proxy=P["f"], sd_hat=v_pool, ood_rank=rk, pi=np.asarray(pi, float))
        )
        # oracle draw using true labels only for evaluation (design unbiasedness holds for any draw)
        rng = np.random.default_rng(seed + 101)
        audited = rng.random(n_pool) < plan_df.pi.to_numpy()
        # ensure exactly ~budget expected; report metrics over Monte Carlo mean of |μ̂-μ|
        errs, top_share, prec = [], [], []
        mu = float(P["y"].mean())
        for b in range(40):
            audited = np.random.default_rng(seed + 200 + b).random(n_pool) < plan_df.pi.to_numpy()
            if audited.sum() < 2:
                continue
            est = estimate(plan_df, audited, P["y"], top=0.2, ci="t")
            errs.append((est["all"]["estimate"] - mu) ** 2)
            top_share.append(audited[rk >= 0.8].mean() if (rk >= 0.8).any() else 0.0)
            # precision among audited for high residual
            prec.append(float(P["valuable"][audited].mean()) if audited.any() else 0.0)
        # also top-B deterministic selection for decision metric
        sel = allocate_budget(np.asarray(pi, float), budget)
        return dict(
            method=name,
            mse_mu=float(np.mean(errs)) if errs else np.nan,
            audit_share_top20_ood=float(np.mean(top_share)) if top_share else np.nan,
            precision_audited_high_residual=float(np.mean(prec)) if prec else np.nan,
            precision_at_B=precision_at_budget(sel, P["valuable"]),
            coverage_valuable=coverage_of_valuable(sel, P["valuable"]),
            n_expected=float(np.sum(pi)),
        )

    rows = [
        eval_pi("uniform", pi_uni),
        eval_pi("ood_tilt_tex", pi_ood),
        eval_pi("po_risk_weights", pi_po),
        eval_pi("two_stage_tokenshap_porisk", pi_two),
        eval_pi(
            "shuffled_po_neg_control",
            inclusion_probs(
                np.maximum(
                    allocation_score(
                        s,
                        shuffled_po_negative_control(po_pool, seed=seed + 7),
                        coverage_gap=gap,
                        cost=cost,
                    ),
                    0,
                )
                + 1e-6,
                rk,
                budget,
                lam=ood_lam,
                alpha=alpha,
            ),
        ),
    ]
    df = pd.DataFrame(rows).sort_values("mse_mu")
    meta = dict(
        n_hist=n_hist,
        n_pool=n_pool,
        budget=budget,
        ood_lambda=ood_lam,
        alpha=alpha,
        po_overlap_hist=po.overlap,
        planted_atom_hit_rate=hit,
        pair_interaction=float(expl["pair_phi"].get("prompt_atom0|response_atom1", 0.0)),
        wall_seconds=round(time.time() - t0, 2),
        latex_source="python/ood_eval/ood_audit.tex",
        outcome_model="RandomForestRegressor",
    )
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "method_comparison.csv", index=False)
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
        pd.Series({a: abs(float(v)) for a, v in expl["atom_phi"].items()}).sort_values(
            ascending=False
        ).to_csv(out / "atom_importance.csv", header=["abs_phi"])
    return df, meta


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="OOD human-audit use case from ood_audit.tex + tokenShap×PO-risk"
    )
    ap.add_argument("--n-hist", type=int, default=400)
    ap.add_argument("--n-pool", type=int, default=500)
    ap.add_argument("--budget", type=int, default=50)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--ntree", type=int, default=60)
    ap.add_argument("--ood-lam", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--out", default="results/token_shap_po_risk_ood_audit")
    args = ap.parse_args(argv)

    frames = []
    last_meta = None
    for r in range(args.reps):
        df, meta = run_usecase(
            n_hist=args.n_hist,
            n_pool=args.n_pool,
            budget=args.budget,
            seed=args.seed + r,
            ntree=args.ntree,
            ood_lam=args.ood_lam,
            alpha=args.alpha,
            out_dir=None if args.reps > 1 else args.out,
        )
        df = df.copy()
        df["rep"] = r
        frames.append(df)
        last_meta = meta
    all_df = pd.concat(frames, ignore_index=True)
    summary = (
        all_df.groupby("method", sort=False)[
            ["mse_mu", "audit_share_top20_ood", "precision_at_B", "coverage_valuable"]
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
    _, last_meta = run_usecase(
        n_hist=args.n_hist,
        n_pool=args.n_pool,
        budget=args.budget,
        seed=args.seed + max(args.reps - 1, 0),
        ntree=args.ntree,
        ood_lam=args.ood_lam,
        alpha=args.alpha,
        out_dir=str(out),
    )
    print("=== OOD human audit (ood_audit.tex) × tokenShap×PO-risk ===")
    print(json.dumps(last_meta, indent=2))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

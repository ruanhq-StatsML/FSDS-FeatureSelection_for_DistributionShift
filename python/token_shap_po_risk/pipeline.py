"""Two-stage loop (Method B) and joint v_PO ablation (Method A)."""
from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence

import numpy as np

from .budget import allocate_budget, allocation_score, quadrant_labels
from .po_risk import PORiskResult, cross_fit_po_risk, shuffled_po_negative_control
from .token_shap import HierarchicalTokenShap


def run_two_stage_loop(
    X: np.ndarray,
    Y: np.ndarray,
    A: np.ndarray,
    value_fn: Callable[[np.ndarray], np.ndarray],
    shap: HierarchicalTokenShap,
    *,
    budget: int,
    coverage_gap: Optional[np.ndarray] = None,
    cost: Optional[np.ndarray] = None,
    subgroup: Optional[np.ndarray] = None,
    subgroup_quota: Optional[Dict[int, int]] = None,
    lambda_tilt: float = 1.0,
    ntree: int = 100,
    seed: int = 2026,
    po_mode: str = "gain",
    run_neg_controls: bool = True,
) -> Dict:
    """Minimal closed loop from the tech note §4 (two-stage, recommended)."""
    po: PORiskResult = cross_fit_po_risk(
        X, Y, A, seed=seed, ntree=ntree, mode=po_mode
    )
    expl = shap.explain_batch(X, value_fn, X_ref=X)
    s = expl["sample_s"]
    score = allocation_score(
        s, po.po_risk, coverage_gap=coverage_gap, cost=cost, lambda_tilt=lambda_tilt
    )
    selected = allocate_budget(
        score, budget, subgroup=subgroup, subgroup_quota=subgroup_quota
    )
    out = dict(
        selected=selected,
        score=score,
        sample_s=s,
        po=po,
        explanation=expl,
        quadrants=quadrant_labels(s, po.po_risk),
    )
    if run_neg_controls:
        out["shuffled_po_selected"] = allocate_budget(
            allocation_score(
                s,
                shuffled_po_negative_control(po.po_risk, seed=seed + 13),
                coverage_gap=coverage_gap,
                cost=cost,
                lambda_tilt=lambda_tilt,
            ),
            budget,
            subgroup=subgroup,
            subgroup_quota=subgroup_quota,
        )
        rng = np.random.default_rng(seed + 17)
        out["random_shap_selected"] = allocate_budget(
            allocation_score(
                rng.random(len(s)),
                po.po_risk,
                coverage_gap=coverage_gap,
                cost=cost,
                lambda_tilt=lambda_tilt,
            ),
            budget,
            subgroup=subgroup,
            subgroup_quota=subgroup_quota,
        )
    return out


def run_joint_vpo_ablation(
    X: np.ndarray,
    Y: np.ndarray,
    A: np.ndarray,
    value_fn: Callable[[np.ndarray], np.ndarray],
    shap: HierarchicalTokenShap,
    *,
    budget: int,
    coverage_gap: Optional[np.ndarray] = None,
    cost: Optional[np.ndarray] = None,
    ntree: int = 100,
    seed: int = 2026,
) -> Dict:
    """Method A ablation: Shapley on v_PO (expensive; not the main claim)."""
    po = cross_fit_po_risk(X, Y, A, seed=seed, ntree=ntree, mode="gain")
    expl = shap.explain_batch(
        X, value_fn, X_ref=X, use_v_po=True, gamma=po.gamma
    )
    score = allocation_score(
        expl["sample_s"], po.po_risk, coverage_gap=coverage_gap, cost=cost
    )
    return dict(
        selected=allocate_budget(score, budget),
        score=score,
        sample_s=expl["sample_s"],
        po=po,
        explanation=expl,
    )

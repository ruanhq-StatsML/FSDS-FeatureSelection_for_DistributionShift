"""tokenShap × PO-risk: multimodal monitoring product loop.

Product claim: localize failing modality atoms (tokenShap), then spend a fixed
audit/cleanup budget on high decision-value units (RF cross-fitted PO-risk).

Primary route (Method B): diagnosis → decision. Joint v_PO-Shapley is ablation only.
"""
from .po_risk import (
    doubly_robust_pseudo_outcome,
    cross_fit_po_risk,
    po_risk_mse,
)
from .token_shap import (
    Atomizer,
    HierarchicalTokenShap,
    BaselineSpec,
)
from .budget import (
    allocate_budget,
    quadrant_labels,
    allocation_score,
)
from .pipeline import run_two_stage_loop, run_joint_vpo_ablation
from .usecase_multimodal_audit import (
    make_multimodal_audit_dgp,
    run_usecase as run_multimodal_audit,
)
from .usecase_ood_human_audit import (
    make_ood_judge_dgp,
    run_usecase as run_ood_human_audit,
)

__all__ = [
    "doubly_robust_pseudo_outcome",
    "cross_fit_po_risk",
    "po_risk_mse",
    "Atomizer",
    "HierarchicalTokenShap",
    "BaselineSpec",
    "allocate_budget",
    "quadrant_labels",
    "allocation_score",
    "run_two_stage_loop",
    "run_joint_vpo_ablation",
    "make_multimodal_audit_dgp",
    "run_multimodal_audit",
    "make_ood_judge_dgp",
    "run_ood_human_audit",
]

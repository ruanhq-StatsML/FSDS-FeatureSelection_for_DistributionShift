"""Pre-registered budget allocation + quadrant ops for tokenShap × PO-risk."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def _norm01(x: np.ndarray) -> np.ndarray:
    """Min-max to [0, 1]. Constant inputs become ones so multiplicative scores stay alive."""
    x = np.asarray(x, dtype=float).ravel()
    lo, hi = np.min(x), np.max(x)
    if hi - lo < 1e-12:
        return np.ones_like(x)
    return (x - lo) / (hi - lo)


def allocation_score(
    s: np.ndarray,
    po_risk: np.ndarray,
    *,
    coverage_gap: Optional[np.ndarray] = None,
    cost: Optional[np.ndarray] = None,
    lambda_tilt: float = 1.0,
) -> np.ndarray:
    """score_i = norm(s_i) * PO-risk_i^λ * coverage_gap / cost_i  (pre-registered rule)."""
    s_n = _norm01(s)
    pr = np.asarray(po_risk, dtype=float).ravel()
    # keep sign for gain mode; use softplus-ish positive mass for ranking stability
    pr_pos = np.maximum(pr, 0.0) if np.any(pr < 0) else pr
    pr_n = _norm01(pr_pos) ** float(lambda_tilt)
    gap = np.ones_like(s_n) if coverage_gap is None else _norm01(coverage_gap)
    c = np.ones_like(s_n) if cost is None else np.maximum(np.asarray(cost, float).ravel(), 1e-6)
    return s_n * pr_n * gap / c


def allocate_budget(
    score: np.ndarray,
    budget: int,
    *,
    subgroup: Optional[np.ndarray] = None,
    subgroup_quota: Optional[Dict[int, int]] = None,
) -> np.ndarray:
    """Return indices of selected units under fixed budget B, optional subgroup quotas."""
    score = np.asarray(score, dtype=float).ravel()
    n = len(score)
    B = int(min(max(budget, 0), n))
    if B == 0:
        return np.array([], dtype=int)
    if subgroup is None or subgroup_quota is None:
        return np.argsort(-score, kind="stable")[:B]

    subgroup = np.asarray(subgroup).ravel()
    selected = []
    remaining = set(range(n))
    # fulfill quotas first
    for g, q in subgroup_quota.items():
        cand = [i for i in remaining if subgroup[i] == g]
        cand.sort(key=lambda i: -score[i])
        take = cand[: int(q)]
        selected.extend(take)
        for i in take:
            remaining.discard(i)
    # fill remainder by global score
    left = B - len(selected)
    if left > 0:
        rest = sorted(remaining, key=lambda i: -score[i])[:left]
        selected.extend(rest)
    return np.asarray(selected[:B], dtype=int)


def quadrant_labels(
    s: np.ndarray,
    po_risk: np.ndarray,
    *,
    s_threshold: Optional[float] = None,
    po_threshold: Optional[float] = None,
) -> np.ndarray:
    """Four-quadrant labels (Method C). Thresholds must be chosen on val, frozen for test."""
    s = np.asarray(s, dtype=float).ravel()
    po = np.asarray(po_risk, dtype=float).ravel()
    if s_threshold is None:
        s_threshold = float(np.median(s))
    if po_threshold is None:
        po_threshold = float(np.median(po))
    high_s = s >= s_threshold
    high_po = po >= po_threshold
    labels = np.empty(len(s), dtype=object)
    labels[high_s & high_po] = "audit_first"
    labels[high_s & ~high_po] = "keep_or_boost"
    labels[~high_s & high_po] = "spurious_or_noise"
    labels[~high_s & ~high_po] = "compress"
    return labels


def precision_at_budget(selected: np.ndarray, valuable: np.ndarray) -> float:
    selected = np.asarray(selected, dtype=int)
    valuable = np.asarray(valuable, dtype=bool).ravel()
    if len(selected) == 0:
        return 0.0
    return float(np.mean(valuable[selected]))


def coverage_of_valuable(selected: np.ndarray, valuable: np.ndarray) -> float:
    selected = np.asarray(selected, dtype=int)
    valuable = np.asarray(valuable, dtype=bool).ravel()
    total = int(valuable.sum())
    if total == 0:
        return 0.0
    return float(valuable[selected].sum() / total)

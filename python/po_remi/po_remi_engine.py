"""PO-ReMi engine: RF DR-learner proxy + PO-risk + OOD filter + minimax weights.

Production note
---------------
Outcome / propensity / tau models are Random Forests, matching the paper's
recommended nuisance stack and the RF conventions in ``llm_eval.fsds_scores``.
The DR pseudo-outcome identity is imported unchanged from that module so the
production-use-case path does not fork the statistical core.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import StratifiedKFold

# Reuse the production PO-risk / DR identity without editing llm_eval.
_HERE = os.path.dirname(os.path.abspath(__file__))
_LLM_EVAL = os.path.join(os.path.dirname(_HERE), "llm_eval")
if _LLM_EVAL not in sys.path:
    sys.path.insert(0, _LLM_EVAL)

from fsds_scores import po_risk, pseudo_outcome  # noqa: E402


DOMAINS_DEFAULT = ("web", "code", "math")


def _as_2d(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be 2D (n, p)")
    if not np.isfinite(X).all():
        raise ValueError("X must be finite")
    return X


def _as_1d(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float).ravel()
    if not np.isfinite(y).all():
        raise ValueError("y must be finite")
    return y


def _rf_regressor(n_features: int, n_samples: int, seed: int, ntree: int) -> RandomForestRegressor:
    """RF outcome / tau model: same leaf / mtry conventions as fsds_scores."""
    return RandomForestRegressor(
        n_estimators=ntree,
        max_features=max(1, round(n_features / 3)),
        min_samples_leaf=max(1, round(np.sqrt(n_samples) / 2)),
        n_jobs=1,
        random_state=seed,
    )


def _rf_classifier(n_features: int, n_samples: int, seed: int, ntree: int) -> RandomForestClassifier:
    """RF propensity / OOD domain classifier (balanced priors)."""
    return RandomForestClassifier(
        n_estimators=ntree,
        max_depth=max(2, int(np.round(np.sqrt(n_features)))),
        min_samples_leaf=max(1, int(np.round(np.sqrt(n_samples) // 2))),
        class_weight="balanced",
        n_jobs=1,
        random_state=seed,
    )


@dataclass
class DomainSnapshot:
    """Validation snapshot for one domain at one reweighting step.

    X : mean-pooled last-layer hidden states (or any fixed embedding of tokens)
    y : next-token loss (or squared residual in [0, 1] after affine rescaling)
    """

    name: str
    X: np.ndarray
    y: np.ndarray

    def __post_init__(self) -> None:
        self.X = _as_2d(self.X)
        self.y = _as_1d(self.y)
        if len(self.X) != len(self.y):
            raise ValueError(f"{self.name}: X/y length mismatch")
        # Per-batch snapshots may be tiny; the engine validates after concat.


@dataclass
class DomainRiskReport:
    domain: str
    mean_loss: float
    # Magnitude of conditional shift (weighting signal): E[psi^2] on overlap.
    # Under pure covariate shift this stays near 0; under concept drift it spikes.
    po_shift: float
    # Residual DR risk after fitting RF-tau (diagnostic; small when tau fits).
    po_risk: float
    ood_frac: float
    overlap: float
    n_kept: int
    tau_l2: float


@dataclass
class WeightUpdate:
    step: int
    method: str
    domain_probs: Dict[str, float]
    reports: Dict[str, DomainRiskReport] = field(default_factory=dict)


def rescale_loss(y: np.ndarray, lo: Optional[float] = None, hi: Optional[float] = None) -> Tuple[np.ndarray, float, float]:
    """Affine-map losses into [0, 1] for the DR residual convention."""
    y = _as_1d(y)
    lo = float(np.min(y) if lo is None else lo)
    hi = float(np.max(y) if hi is None else hi)
    if hi <= lo + 1e-12:
        return np.zeros_like(y), lo, hi
    return np.clip((y - lo) / (hi - lo), 0.0, 1.0), lo, hi


class DRLearnerProxy:
    """Cross-fitted RF doubly-robust learner for Delta E[Y | X] across batches.

    T=0 is the reference (pre-drift / historical) batch; T=1 is the current
    validation batch. Outcome models are RandomForestRegressor; propensity is
    RandomForestClassifier. Tau is fit on the pooled DR pseudo-outcomes.
    """

    def __init__(self, ntree: int = 80, n_folds: int = 3, clip: float = 0.02, seed: int = 2026):
        self.ntree = ntree
        self.n_folds = n_folds
        self.clip = clip
        self.seed = seed

    def fit_predict(
        self,
        X_ref: np.ndarray,
        y_ref: np.ndarray,
        X_new: np.ndarray,
        y_new: np.ndarray,
    ) -> dict:
        X_ref, X_new = _as_2d(X_ref), _as_2d(X_new)
        y_ref, y_new = _as_1d(y_ref), _as_1d(y_new)
        if X_ref.shape[1] != X_new.shape[1]:
            raise ValueError("reference and new feature dims must match")

        # Standardize with reference moments (not a joint min-max). Pure covariate
        # shift keeps the same conditional map in this scale; clipping artifacts
        # from mapping into [0,1] are avoided — DR identities do not need [0,1].
        mu_r = float(np.mean(y_ref))
        sd_r = float(np.std(y_ref))
        sd_r = sd_r if sd_r > 1e-8 else 1.0
        y_ref_z = (y_ref - mu_r) / sd_r
        y_new_z = (y_new - mu_r) / sd_r

        X = np.vstack([X_ref, X_new])
        Y = np.r_[y_ref_z, y_new_z]
        T = np.r_[np.zeros(len(X_ref), dtype=int), np.ones(len(X_new), dtype=int)]
        n, p = X.shape
        mu0 = np.empty(n)
        mu1 = np.empty(n)
        pi = np.empty(n)
        psi = np.empty(n)

        folds = StratifiedKFold(self.n_folds, shuffle=True, random_state=self.seed)
        for fold, (tr, te) in enumerate(folds.split(X, T)):
            a0, a1 = tr[T[tr] == 0], tr[T[tr] == 1]
            if len(a0) < 4 or len(a1) < 4:
                # Degenerate fold: fall back to global arm means.
                m0 = float(Y[T == 0].mean())
                m1 = float(Y[T == 1].mean())
                mu0[te] = m0
                mu1[te] = m1
                pi[te] = 0.5
            else:
                m0 = _rf_regressor(p, len(a0), self.seed + fold, self.ntree).fit(X[a0], Y[a0])
                m1 = _rf_regressor(p, len(a1), self.seed + fold + 17, self.ntree).fit(X[a1], Y[a1])
                e = _rf_classifier(p, len(tr), self.seed + fold + 31, self.ntree).fit(X[tr], T[tr])
                mu0[te] = m0.predict(X[te])
                mu1[te] = m1.predict(X[te])
                pi[te] = e.predict_proba(X[te])[:, 1]
            psi[te] = pseudo_outcome(Y[te], T[te], mu0[te], mu1[te], pi[te], clip=self.clip)

        tau_model = _rf_regressor(p, n, self.seed + 100, self.ntree).fit(X, psi)
        tau = tau_model.predict(X)
        risk = po_risk(tau, Y, T, mu0, mu1, pi, clip=self.clip)
        overlap = float(np.mean((pi >= self.clip) & (pi <= 1.0 - self.clip)))
        return dict(
            tau=tau,
            psi=psi,
            pi=pi,
            mu0=mu0,
            mu1=mu1,
            po_risk=float(risk),
            overlap=overlap,
            y_lo=mu_r,
            y_hi=mu_r + sd_r,
            T=T,
            Y=Y,
            X=X,
        )


class OODFilter:
    """Drop rows with extreme propensity (weak overlap) before risk aggregation."""

    def __init__(self, clip: float = 0.05):
        self.clip = clip

    def mask(self, pi: np.ndarray, T: np.ndarray) -> np.ndarray:
        pi = np.asarray(pi, float).ravel()
        T = np.asarray(T, int).ravel()
        keep = (pi >= self.clip) & (pi <= 1.0 - self.clip)
        # Always keep enough of each arm for a stable mean.
        for arm in (0, 1):
            idx = np.where(T == arm)[0]
            if keep[idx].sum() < max(4, len(idx) // 5):
                keep[idx] = True
        return keep


def softmax_minimax(
    scores: Mapping[str, float],
    prev: Mapping[str, float],
    *,
    temperature: float = 1.0,
    step_size: float = 0.35,
    floor: float = 0.05,
) -> Dict[str, float]:
    """DoReMi-style mirror descent / exponentiated-gradient on domain scores.

    Higher score => higher next-step sampling weight. ``floor`` keeps every
    domain alive so the sampler never collapses.
    """
    names = list(scores.keys())
    s = np.array([float(scores[d]) for d in names], dtype=float)
    p = np.array([float(prev[d]) for d in names], dtype=float)
    p = np.clip(p, 1e-8, None)
    p = p / p.sum()
    # Center scores so a uniform baseline stays put.
    s = s - s.mean()
    logits = np.log(p) + step_size * (s / max(temperature, 1e-6))
    logits = logits - logits.max()
    w = np.exp(logits)
    w = w / w.sum()
    # Enforce a hard floor that survives renormalization: give each domain
    # ``floor``, then distribute the residual mass by the unconstrained weights.
    k = len(w)
    floor = float(min(max(floor, 0.0), 1.0 / k))
    residual = 1.0 - k * floor
    w = floor + residual * (w / w.sum())
    return {d: float(wi) for d, wi in zip(names, w)}


class DoReMiEngine:
    """Loss-chasing baseline: minimax on excess validation loss per domain.

    Excess = mean(current loss) - mean(reference loss). This matches the
    DoReMi intuition of chasing domains that got harder relative to a reference
    run, and keeps pre-inject weights near-uniform when domains are calibrated.
    """

    def __init__(
        self,
        domains: Sequence[str] = DOMAINS_DEFAULT,
        init_probs: Optional[Mapping[str, float]] = None,
        temperature: float = 1.0,
        step_size: float = 0.45,
        floor: float = 0.05,
    ):
        self.domains = tuple(domains)
        if init_probs is None:
            u = 1.0 / len(self.domains)
            self.probs = {d: u for d in self.domains}
        else:
            self.probs = {d: float(init_probs[d]) for d in self.domains}
        self.temperature = temperature
        self.step_size = step_size
        self.floor = floor
        self.reference_loss: Dict[str, float] = {}
        self.history: List[WeightUpdate] = []

    def set_reference(self, snaps: Mapping[str, DomainSnapshot]) -> None:
        for d in self.domains:
            if len(snaps[d].y) < 8:
                raise ValueError(f"{d}: need >=8 validation rows, got {len(snaps[d].y)}")
        self.reference_loss = {d: float(np.mean(snaps[d].y)) for d in self.domains}

    def update(self, step: int, snaps: Mapping[str, DomainSnapshot]) -> WeightUpdate:
        reports = {}
        scores = {}
        for d in self.domains:
            y = snaps[d].y
            mean_loss = float(np.mean(y))
            reports[d] = DomainRiskReport(
                domain=d,
                mean_loss=mean_loss,
                po_shift=float("nan"),
                po_risk=float("nan"),
                ood_frac=0.0,
                overlap=float("nan"),
                n_kept=len(y),
                tau_l2=float("nan"),
            )
            ref = self.reference_loss.get(d, mean_loss)
            scores[d] = mean_loss - ref
        self.probs = softmax_minimax(
            scores, self.probs, temperature=self.temperature, step_size=self.step_size, floor=self.floor
        )
        upd = WeightUpdate(step=step, method="doremi", domain_probs=dict(self.probs), reports=reports)
        self.history.append(upd)
        return upd


class POReMiEngine:
    """PO-risk driven minimax mixer.

    For each domain, compare the frozen reference snapshot against the current
    validation snapshot with an RF DR-learner. Aggregate PO-risk only on the
    OOD-filtered overlap set, then run the same mirror-descent update as DoReMi
    but on PO-risk instead of raw loss.
    """

    def __init__(
        self,
        domains: Sequence[str] = DOMAINS_DEFAULT,
        init_probs: Optional[Mapping[str, float]] = None,
        ntree: int = 80,
        n_folds: int = 3,
        clip: float = 0.02,
        ood_clip: float = 0.05,
        temperature: float = 1.0,
        step_size: float = 0.45,
        floor: float = 0.05,
        seed: int = 2026,
    ):
        self.domains = tuple(domains)
        if init_probs is None:
            u = 1.0 / len(self.domains)
            self.probs = {d: u for d in self.domains}
        else:
            self.probs = {d: float(init_probs[d]) for d in self.domains}
        self.learner = DRLearnerProxy(ntree=ntree, n_folds=n_folds, clip=clip, seed=seed)
        self.ood = OODFilter(clip=ood_clip)
        self.temperature = temperature
        self.step_size = step_size
        self.floor = floor
        self.seed = seed
        self.reference: Dict[str, DomainSnapshot] = {}
        self.baseline_po: Dict[str, float] = {}
        self.history: List[WeightUpdate] = []

    def set_reference(self, snaps: Mapping[str, DomainSnapshot]) -> None:
        for d in self.domains:
            if len(snaps[d].y) < 8:
                raise ValueError(f"{d}: need >=8 validation rows, got {len(snaps[d].y)}")
        self.reference = {d: snaps[d] for d in self.domains}
        # Null baseline: split reference in half and measure finite-sample PO-shift
        # under no true drift. Excess PO-shift = current - baseline.
        self.baseline_po = {}
        rng = np.random.default_rng(self.seed)
        for d in self.domains:
            ref = snaps[d]
            idx = rng.permutation(len(ref.y))
            mid = len(idx) // 2
            a, b = idx[:mid], idx[mid:]
            if len(a) < 16 or len(b) < 16:
                self.baseline_po[d] = 0.0
                continue
            fit = self.learner.fit_predict(ref.X[a], ref.y[a], ref.X[b], ref.y[b])
            keep = self.ood.mask(fit["pi"], fit["T"])
            self.baseline_po[d] = float(
                po_risk(
                    np.zeros(int(keep.sum())),
                    fit["Y"][keep],
                    fit["T"][keep],
                    fit["mu0"][keep],
                    fit["mu1"][keep],
                    fit["pi"][keep],
                    clip=self.learner.clip,
                )
            )

    def domain_po_risk(self, domain: str, current: DomainSnapshot) -> DomainRiskReport:
        if domain not in self.reference:
            raise RuntimeError("call set_reference() before update()")
        ref = self.reference[domain]
        fit = self.learner.fit_predict(ref.X, ref.y, current.X, current.y)
        keep = self.ood.mask(fit["pi"], fit["T"])
        # Null-tau PO-risk == E[psi^2]: Neyman-orthogonal magnitude of P(Y|X) shift.
        shift = po_risk(
            np.zeros(int(keep.sum())),
            fit["Y"][keep],
            fit["T"][keep],
            fit["mu0"][keep],
            fit["mu1"][keep],
            fit["pi"][keep],
            clip=self.learner.clip,
        )
        risk = po_risk(
            fit["tau"][keep],
            fit["Y"][keep],
            fit["T"][keep],
            fit["mu0"][keep],
            fit["mu1"][keep],
            fit["pi"][keep],
            clip=self.learner.clip,
        )
        # Fraction of *current* rows flagged as extreme propensity.
        new_pi = fit["pi"][fit["T"] == 1]
        ood_frac = float(np.mean((new_pi < self.ood.clip) | (new_pi > 1.0 - self.ood.clip)))
        tau_new = fit["tau"][fit["T"] == 1]
        return DomainRiskReport(
            domain=domain,
            mean_loss=float(np.mean(current.y)),
            po_shift=float(shift),
            po_risk=float(risk),
            ood_frac=ood_frac,
            overlap=float(fit["overlap"]),
            n_kept=int(keep.sum()),
            tau_l2=float(np.mean(tau_new ** 2)),
        )

    def update(self, step: int, snaps: Mapping[str, DomainSnapshot]) -> WeightUpdate:
        reports = {d: self.domain_po_risk(d, snaps[d]) for d in self.domains}
        scores = {
            d: max(reports[d].po_shift - self.baseline_po.get(d, 0.0), 0.0) for d in self.domains
        }
        self.probs = softmax_minimax(
            scores, self.probs, temperature=self.temperature, step_size=self.step_size, floor=self.floor
        )
        upd = WeightUpdate(step=step, method="po_remi", domain_probs=dict(self.probs), reports=reports)
        self.history.append(upd)
        return upd


def engine_from_hidden_states(
    method: str,
    domains: Sequence[str] = DOMAINS_DEFAULT,
    **kwargs,
):
    """Factory used by a HuggingFace training loop every ``reweight_every`` steps."""
    if method == "doremi":
        return DoReMiEngine(domains=domains, **{k: v for k, v in kwargs.items() if k in DoReMiEngine.__init__.__code__.co_varnames})
    if method == "po_remi":
        return POReMiEngine(domains=domains, **{k: v for k, v in kwargs.items() if k in POReMiEngine.__init__.__code__.co_varnames})
    raise ValueError(f"unknown method {method}")

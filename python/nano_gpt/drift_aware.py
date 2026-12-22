"""Drift-aware mix-weight controller for post-training data ratios.

Maps batch-level drift tests (tree loss permutation + residual / R-risk proxy)
onto TokenMixer weights:

  - benign shift  -> keep base mix ratio (passthrough)
  - concept drift -> down-weight the drifted source, optionally refresh_gate
  - sample weights -> clip(1 - beta * local_attribution, w_min, 1)

Designed to plug into config/finance_gen_mix.py without changing the GPT loop
beyond an occasional mixer.set_weights(...) call.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Iterable, Mapping, Optional

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split


@dataclass
class DriftConfig:
    enable: bool = True
    alpha: float = 0.05
    beta: float = 0.5
    gamma: float = 0.35
    benign_passthrough: bool = True
    refresh_gate: bool = True
    tau: float = 0.7
    update_every: int = 50
    n_perm: int = 200
    w_min: float = 0.15
    target_source: str = "finance"
    seed: int = 0

    @classmethod
    def from_mapping(cls, raw: Optional[Mapping]) -> "DriftConfig":
        if not raw:
            return cls(enable=False)
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in dict(raw).items() if k in known})


@dataclass
class DriftReport:
    p_tree: float
    p_rrisk: float
    benign: bool
    concept: bool
    strength: float
    refresh: bool
    top_features: list
    weights: Dict[str, float]
    sample_weights_mean: float

    def to_dict(self) -> dict:
        return asdict(self)


class DriftAwareRewardSynthesizer:
    """Fit on a reference panel (e.g. finance tabular / quant factors), score new batches."""

    def __init__(self, cfg: DriftConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.model: Optional[RandomForestRegressor] = None
        self.val_loss: Optional[np.ndarray] = None
        self.feature_names: list[str] = []
        self.X_ref: Optional[np.ndarray] = None
        self.y_ref: Optional[np.ndarray] = None

    def fit_reference(self, X: np.ndarray, y: np.ndarray, feature_names: Optional[Iterable[str]] = None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        if len(X) < 40:
            raise ValueError("Need >=40 reference rows for a stable tree/R-risk probe")
        Xtr, Xval, ytr, yval = train_test_split(X, y, test_size=0.3, random_state=self.cfg.seed)
        leaf = max(1, int(np.sqrt(len(Xtr)) / 2))
        self.model = RandomForestRegressor(
            n_estimators=120, min_samples_leaf=leaf, random_state=self.cfg.seed, n_jobs=-1
        ).fit(Xtr, ytr)
        self.val_loss = (self.model.predict(Xval) - yval) ** 2
        self.X_ref, self.y_ref = X.copy(), y.copy()
        self.feature_names = list(feature_names) if feature_names is not None else [f"f{i}" for i in range(X.shape[1])]
        return self

    def _perm_p(self, a: np.ndarray, b: np.ndarray) -> float:
        obs = float(b.mean() - a.mean())
        pool = np.concatenate([a, b])
        n_a = len(a)
        cnt = 0
        for _ in range(self.cfg.n_perm):
            self.rng.shuffle(pool)
            if pool[n_a:].mean() - pool[:n_a].mean() >= obs:
                cnt += 1
        return (cnt + 1) / (self.cfg.n_perm + 1)

    def _fit_rf(self, X: np.ndarray, y: np.ndarray) -> RandomForestRegressor:
        leaf = max(1, int(np.sqrt(len(X)) / 2))
        return RandomForestRegressor(
            n_estimators=40, min_samples_leaf=leaf, random_state=self.cfg.seed, n_jobs=-1
        ).fit(X, y)

    def _rrisk_p(self, X_new: np.ndarray, y_new: np.ndarray) -> float:
        """Permute-then-refit disagreement proxy for R-risk (Algorithm 2 style).

        Statistic = MSE(m_ref(X_new) - m_new(X_new)). Under a shared conditional
        mean this stays small; under concept drift the two fits disagree. Null
        distribution: pool labels, reshuffle into (ref, new), refit m_new.
        """
        assert self.model is not None and self.X_ref is not None and self.y_ref is not None
        pred_ref = self.model.predict(X_new)
        m_new = self._fit_rf(X_new, y_new)
        obs = float(np.mean((pred_ref - m_new.predict(X_new)) ** 2))

        y_pool = np.concatenate([self.y_ref, y_new])
        n_ref = len(self.y_ref)
        cnt = 0
        # Fewer refits than n_perm: disagreement refits are the expensive step.
        B = max(20, min(40, self.cfg.n_perm // 3))
        for _ in range(B):
            self.rng.shuffle(y_pool)
            y_perm = y_pool[n_ref:]
            m_perm = self._fit_rf(X_new, y_perm)
            stat = float(np.mean((pred_ref - m_perm.predict(X_new)) ** 2))
            if stat >= obs:
                cnt += 1
        return (cnt + 1) / (B + 1)

    def local_attribution(self, X: np.ndarray) -> np.ndarray:
        assert self.model is not None
        imp = np.asarray(self.model.feature_importances_, dtype=np.float64)
        imp = imp / (imp.sum() + 1e-12)
        # sample-level soft score: absolute contribution of top drifting features
        top = np.argsort(imp)[-min(5, len(imp)):]
        score = np.abs(X[:, top]) @ imp[top]
        score = (score - score.min()) / (np.ptp(score) + 1e-12)
        return score

    def score_batch(self, X_new: np.ndarray, y_new: np.ndarray) -> DriftReport:
        if self.model is None or self.val_loss is None:
            raise RuntimeError("Call fit_reference first")
        X_new = np.asarray(X_new, dtype=np.float64)
        y_new = np.asarray(y_new, dtype=np.float64).ravel()
        loss_new = (self.model.predict(X_new) - y_new) ** 2
        p_tree = self._perm_p(self.val_loss, loss_new)
        p_rrisk = self._rrisk_p(X_new, y_new)
        alpha = self.cfg.alpha
        benign = (p_tree < alpha) and (p_rrisk >= alpha)
        concept = (p_tree < alpha) and (p_rrisk < alpha)
        # Normalize by the strongest attainable p under B permutations: 1/(B+1).
        p_min = 1.0 / (self.cfg.n_perm + 1)
        p_obs = max(min(p_tree, p_rrisk), p_min)
        strength = float(np.clip(np.log(p_obs) / np.log(p_min), 0.0, 1.0))
        imp = self.model.feature_importances_
        top_idx = np.argsort(imp)[-5:][::-1]
        top = [(self.feature_names[i], float(imp[i])) for i in top_idx]
        refresh = bool(self.cfg.refresh_gate and concept and strength >= self.cfg.tau)
        return DriftReport(
            p_tree=p_tree,
            p_rrisk=p_rrisk,
            benign=benign,
            concept=concept,
            strength=strength,
            refresh=refresh,
            top_features=top,
            weights={},
            sample_weights_mean=1.0,
        )

    def synthesize_weights(
        self,
        base_weights: Mapping[str, float],
        report: DriftReport,
        local_drift: Optional[np.ndarray] = None,
    ) -> tuple[Dict[str, float], np.ndarray, DriftReport]:
        """Return (mix_weights, sample_weights, filled_report)."""
        names = list(base_weights)
        base = np.asarray([base_weights[n] for n in names], dtype=float)
        base = base / base.sum()
        w_mix = base.copy()
        target = self.cfg.target_source
        if target not in names:
            raise KeyError(f"target_source={target!r} not in weights {names}")

        if not self.cfg.enable:
            sw = np.ones(1 if local_drift is None else len(local_drift))
            report.weights = dict(zip(names, w_mix.tolist()))
            report.sample_weights_mean = float(sw.mean())
            return report.weights, sw, report

        if self.cfg.benign_passthrough and report.benign:
            sw = np.ones(1 if local_drift is None else len(local_drift))
            report.weights = dict(zip(names, w_mix.tolist()))
            report.sample_weights_mean = float(sw.mean())
            return report.weights, sw, report

        if report.concept:
            # Down-weight the drifted source; redistribute to the rest.
            t = names.index(target)
            shrink = max(self.cfg.w_min, 1.0 - self.cfg.gamma * report.strength)
            w_mix[t] *= shrink
            w_mix = w_mix / w_mix.sum()

        if local_drift is None:
            sw = np.ones(1)
        else:
            sw = np.clip(1.0 - self.cfg.beta * np.asarray(local_drift), self.cfg.w_min, 1.0)

        report.weights = dict(zip(names, w_mix.tolist()))
        report.sample_weights_mean = float(np.mean(sw))
        return report.weights, sw, report


class DriftAwareWeightController:
    """Orchestrates reference fit + periodic reweighting for TokenMixer."""

    def __init__(self, cfg: DriftConfig, base_weights: Mapping[str, float]):
        self.cfg = cfg
        self.base_weights = {k: float(v) for k, v in base_weights.items()}
        self.synth = DriftAwareRewardSynthesizer(cfg)
        self.last_report: Optional[DriftReport] = None
        self.history: list[dict] = []

    def fit_reference(self, X, y, feature_names=None):
        self.synth.fit_reference(X, y, feature_names=feature_names)
        return self

    def maybe_update(self, step: int, X_new, y_new) -> Optional[DriftReport]:
        if not self.cfg.enable:
            return None
        if step % max(1, self.cfg.update_every) != 0:
            return None
        report = self.synth.score_batch(X_new, y_new)
        local = self.synth.local_attribution(X_new)
        weights, sw, report = self.synth.synthesize_weights(self.base_weights, report, local)
        report.sample_weights_mean = float(sw.mean())
        self.last_report = report
        self.history.append({"step": step, **report.to_dict()})
        return report

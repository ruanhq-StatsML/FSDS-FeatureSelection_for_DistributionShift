"""Mixture-of-sources token window sampler over memmap .bin shards."""
from __future__ import annotations
from pathlib import Path
from typing import Mapping, Optional

import numpy as np

from drift_aware import DriftAwareWeightController, DriftConfig, DriftReport


class TokenMixer:
    def __init__(self, sources, weights, block_size=256, batch_size=16,
                 device="cpu", seed=42, dtype="uint16"):
        self.names = list(sources)
        self.block_size, self.batch_size, self.device = block_size, batch_size, device
        if block_size < 1 or batch_size < 1 or set(weights) != set(sources):
            raise ValueError("Positive sizes and matching source/weight keys required")
        self.rng = {s: np.random.default_rng(seed + i) for i, s in enumerate(("train", "val"))}
        self.data = {s: {} for s in self.rng}
        for split in self.data:
            for name, directory in sources.items():
                path = Path(directory) / f"{split}.bin"
                if not path.exists():
                    raise FileNotFoundError(path)
                if path.stat().st_size % np.dtype(dtype).itemsize:
                    raise ValueError(f"Invalid byte length: {path}")
                data = np.memmap(path, dtype=dtype, mode="r")
                if len(data) <= block_size:
                    raise ValueError(f"Need at least block_size + 1 tokens: {path}")
                self.data[split][name] = data
        self.counts = np.zeros(len(self.names), dtype=np.int64)
        self.base_weights = {k: float(v) for k, v in weights.items()}
        self.set_weights(weights)

    def set_weights(self, weights):
        if set(weights) != set(self.names):
            raise ValueError("Weight keys must match sources")
        p = np.asarray([weights[n] for n in self.names], dtype=float)
        if not np.isfinite(p).all() or (p < 0).any() or p.sum() <= 0:
            raise ValueError("Weights must be finite, nonnegative, with positive sum")
        self.p = p / p.sum()

    def current_weights(self):
        return dict(zip(self.names, self.p.tolist()))

    def numpy_batch(self, split="train", source=None):
        rng = self.rng[split]
        # Validation defaults to equal weights, independent of the training recipe.
        p = self.p if split == "train" else np.ones(len(self.names)) / len(self.names)
        chosen = (rng.choice(len(self.names), self.batch_size, p=p) if source is None
                  else np.full(self.batch_size, self.names.index(source)))
        windows = np.empty((self.batch_size, self.block_size + 1), dtype=np.int64)
        for k in np.unique(chosen):
            rows = np.flatnonzero(chosen == k)
            data = self.data[split][self.names[k]]
            starts = rng.integers(len(data) - self.block_size, size=len(rows))
            for row, start in zip(rows, starts):
                windows[row] = data[start:start + self.block_size + 1]
        if split == "train":
            self.counts += np.bincount(chosen, minlength=len(self.names))
        return windows[:, :-1].copy(), windows[:, 1:].copy()

    def get_batch(self, split="train", source=None):
        import torch
        return tuple(torch.from_numpy(a).to(self.device)
                     for a in self.numpy_batch(split, source))

    def observed_weights(self):
        return dict(zip(self.names, (self.counts / max(1, self.counts.sum())).tolist()))


class DriftAwareTokenMixer(TokenMixer):
    """TokenMixer whose train mix ratios are gated by DriftAwareWeightController."""

    def __init__(self, sources, weights, drift_cfg: Optional[Mapping] = None, **kwargs):
        super().__init__(sources, weights, **kwargs)
        self.drift_cfg = DriftConfig.from_mapping(drift_cfg)
        self.controller = DriftAwareWeightController(self.drift_cfg, self.base_weights)
        self.last_report: Optional[DriftReport] = None

    def attach_finance_panel(self, X, y, feature_names=None):
        if self.drift_cfg.enable:
            self.controller.fit_reference(X, y, feature_names=feature_names)
        return self

    def maybe_reweight(self, step: int, X_new, y_new) -> Optional[DriftReport]:
        report = self.controller.maybe_update(step, X_new, y_new)
        if report is None:
            return None
        self.last_report = report
        self.set_weights(report.weights)
        return report


def evaluate_sources(model, mixer, batches=20, seed=2026):
    """Fixed validation windows per source across recipes/checkpoints; equal macro CE."""
    import torch
    if batches < 1:
        raise ValueError("batches must be positive")
    previous_rng, was_training = mixer.rng["val"], model.training
    mixer.rng["val"] = np.random.default_rng(seed)
    losses = {}
    model.eval()
    try:
        with torch.no_grad():
            for name in mixer.names:
                losses[name] = float(np.mean([
                    model(*mixer.get_batch("val", name))[1].item() for _ in range(batches)
                ]))
    finally:
        mixer.rng["val"] = previous_rng
        model.train(was_training)
    return {"per_source": losses, "macro_ce": sum(losses.values()) / len(losses)}

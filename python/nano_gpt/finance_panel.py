"""Lightweight finance panel for drift probes (quant factor toy + optional bank32nh).

Used by DriftAwareTokenMixer as the tabular reference / new-batch stream that
decides whether the *finance* text mix weight should shrink.
"""
from __future__ import annotations
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd


class QuantWorld:
    """One factor economy; draw reference / shifted batches from the same loadings."""

    def __init__(self, p: int = 32, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.p = p
        self.L = self.rng.normal(size=(p, 6))
        self.L /= np.linalg.norm(self.L, axis=1, keepdims=True) + 1e-12
        self.signal = self.rng.choice(p, size=max(4, p // 8), replace=False)
        self.beta = np.zeros(p)
        self.beta[self.signal] = self.rng.choice([-0.6, 0.6], size=len(self.signal))
        self._mu = None
        self._sd = None

    def _draw_raw(self, n: int) -> np.ndarray:
        F = self.rng.normal(size=(n, 6))
        return np.sqrt(0.5) * (F @ self.L.T) + np.sqrt(0.5) * self.rng.normal(size=(n, self.p))

    def _fit_scaler(self, *Xs):
        pooled = np.vstack(Xs)
        self._mu, self._sd = pooled.mean(0), pooled.std(0) + 1e-8

    def _scale(self, X: np.ndarray) -> np.ndarray:
        if self._mu is None:
            raise RuntimeError("Call draw_pair / set scaler first")
        return (X - self._mu) / self._sd

    def draw_pair(
        self,
        n: int = 800,
        shift: str = "none",
        shift_ratio: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (X_ref, y_ref, X_new, y_new) under a shared scaler."""
        X0 = self._draw_raw(n)
        X1 = self._draw_raw(n)
        beta1 = self.beta.copy()

        if shift == "benign":
            # Covariate-only: heavy non-signal inflation; E[Y|signal] unchanged.
            noise = self.rng.normal(0, 3.0 * shift_ratio, size=X1.shape)
            mask = np.ones(self.p, dtype=bool)
            mask[self.signal] = False
            X1[:, mask] = X1[:, mask] * (1.0 + 1.5 * shift_ratio) + noise[:, mask]
        elif shift == "concept":
            flip = self.signal[: max(1, len(self.signal) // 2)]
            beta1 = self.beta.copy()
            beta1[flip] *= -1.0 * (0.5 + shift_ratio)
        elif shift != "none":
            raise ValueError(f"Unknown shift={shift!r}")

        self._fit_scaler(X0, X1)
        X0s, X1s = self._scale(X0), self._scale(X1)
        y0 = X0s @ self.beta + self.rng.normal(0, 0.5, size=n)
        y1 = X1s @ beta1 + self.rng.normal(0, 0.5, size=n)
        return X0s, y0, X1s, y1

    def draw_new(self, n: int, shift: str = "none", shift_ratio: float = 1.0):
        """New batch under an already-fitted scaler (online probe)."""
        if self._mu is None:
            raise RuntimeError("draw_pair first to freeze the scaler")
        X1 = self._draw_raw(n)
        beta1 = self.beta.copy()
        if shift == "benign":
            noise = self.rng.normal(0, 3.0 * shift_ratio, size=X1.shape)
            mask = np.ones(self.p, dtype=bool)
            mask[self.signal] = False
            X1[:, mask] = X1[:, mask] * (1.0 + 1.5 * shift_ratio) + noise[:, mask]
        elif shift == "concept":
            flip = self.signal[: max(1, len(self.signal) // 2)]
            beta1[flip] *= -1.0 * (0.5 + shift_ratio)
        X1s = self._scale(X1)
        y1 = X1s @ beta1 + self.rng.normal(0, 0.5, size=n)
        return X1s, y1


def make_quant_panel(
    n: int = 800,
    p: int = 32,
    seed: int = 0,
    shift: str = "none",
    shift_ratio: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return QuantWorld(p=p, seed=seed).draw_pair(n=n, shift=shift, shift_ratio=shift_ratio)


def load_bank_panel(
    csv_path: Optional[Path] = None,
    seed: int = 0,
    new_frac: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list]:
    """Split bank32nh into reference / new batches (time-agnostic random split)."""
    if csv_path is None:
        csv_path = Path(__file__).resolve().parents[2] / "real_data" / "tabular_datasets" / "df_bank32nh.csv"
    df = pd.read_csv(csv_path)
    y_col = "Y" if "Y" in df.columns else df.columns[-1]
    y = df[y_col].to_numpy(dtype=np.float64)
    X = df.drop(columns=[y_col]).to_numpy(dtype=np.float64)
    names = [c for c in df.columns if c != y_col]
    mu, sd = X.mean(0), X.std(0) + 1e-8
    X = (X - mu) / sd
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    cut = int(len(X) * (1.0 - new_frac))
    i0, i1 = idx[:cut], idx[cut:]
    return X[i0], y[i0], X[i1], y[i1], names
